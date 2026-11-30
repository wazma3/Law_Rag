"""FastAPI 应用：REST + SSE + WebSocket 三套接口。"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.logging import logger
from app.services.qa_service import QAService

STATIC_DIR = settings.ROOT / "static"

app = FastAPI(
    title="律智 LegalMind API",
    description="基于 RAG 的智能法律问答系统",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_service: QAService | None = None


def get_service() -> QAService:
    """懒加载：首次请求时才加载模型，避免 import 即占显存。"""
    global _service
    if _service is None:
        _service = QAService()
    return _service


# ------------------------------------------------------------------ models
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = None
    role: str = "public"
    domain: Optional[str] = None


class CitationOut(BaseModel):
    index: int
    domain: str
    title: str
    article_no: str = ""
    case_no: str = ""
    effective_date: str = ""
    snippet: str = ""
    score: float = 0.0


class AskResponse(BaseModel):
    answer: str
    session_id: str
    intent: str = ""
    strategy: str = ""
    source: str = "rag"
    cached: bool = False
    role: str = "public"
    citations: list[CitationOut] = []
    latency_ms: int = 0


# ------------------------------------------------------------------ routes
@app.get("/", include_in_schema=False)
async def index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(500, "static/index.html 不存在")
    return FileResponse(index_file)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """浏览器默认会直接请求根路径的 favicon.ico。"""
    icon_file = STATIC_DIR / "favicon.ico"
    if not icon_file.exists():
        raise HTTPException(404, "favicon.ico 不存在")
    return FileResponse(icon_file, media_type="image/x-icon")


@app.get("/health")
async def health():
    """轻量健康检查：不加载 embedding / reranker 模型，避免首屏等待 40 秒。"""
    redis_ok = False
    try:
        import redis as redis_lib

        redis_ok = bool(
            redis_lib.Redis(
                host=settings.REDIS_HOST, port=settings.REDIS_PORT,
                password=settings.REDIS_PASSWORD, db=settings.REDIS_DB,
                socket_timeout=2,
            ).ping()
        )
    except Exception:  # noqa: BLE001
        redis_ok = False

    collections: dict[str, int] = {}
    try:
        from pymilvus import MilvusClient

        client = MilvusClient(
            uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}",
            db_name=settings.MILVUS_DB,          # 必须指定业务库，否则查的是 default
        )
        for name in settings.COLLECTIONS.values():
            try:
                client.flush(name)
                collections[name] = int(client.get_collection_stats(name).get("row_count", 0))
            except Exception:  # noqa: BLE001
                collections[name] = 0
    except Exception:  # noqa: BLE001
        collections = {}

    return {
        "status": "ok",
        "llm": settings.LLM_MODEL,
        "device": settings.DEVICE,
        "redis": redis_ok,
        "milvus": bool(collections),
        "collections": collections,
        "service_loaded": _service is not None,
    }


@app.get("/api/meta")
async def meta():
    """前端初始化用：领域、示例问题、版本、可选角色。"""
    from app.core.access import visible_levels

    return {
        "app": "律智 LegalMind",
        "version": "0.1.0",
        "domains": [
            {"key": "law", "label": "法律法规", "desc": "法条原文、司法解释、效力状态"},
            {"key": "case", "label": "裁判文书", "desc": "类案检索、裁判要旨、案号溯源"},
            {"key": "contract", "label": "合同条款", "desc": "条款定位、风险提示、审查清单"},
            {"key": "faq", "label": "实务问答", "desc": "流程、材料、时效等高频问题"},
        ],
        # 角色 -> 可见密级，前端用来展示「当前可见范围」
        "roles": [
            {"key": role, "label": label, "levels": visible_levels(role)}
            for role, label in (("public", "公开用户"), ("intern", "实习律师"), ("partner", "合伙人"))
        ],
        "examples": [
            "公司不交社保，员工能主张什么权利？",
            "试用期被辞退有没有补偿？",
            "民间借贷利率超过多少算高利贷？",
            "离婚时婚前买的房子怎么分割？",
            "帮我看看这份采购合同的违约责任条款有什么风险",
        ],
    }


@app.post("/api/session")
async def create_session():
    return {"session_id": str(uuid.uuid4())}


@app.get("/api/history/{session_id}")
async def get_history(session_id: str, limit: int = Query(5, ge=1, le=20)):
    return {"session_id": session_id, "history": get_service().faq.get_history(session_id, limit)}


@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    get_service().faq.clear_history(session_id)
    return {"status": "success"}


@app.post("/api/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    result = get_service().answer(req.question, req.session_id, req.role, req.domain)
    # citations 是 dataclass，Pydantic v2 不会自动把嵌套 dataclass 转成 CitationOut，
    # 必须先 asdict（此前引用数 >0 时会 500）
    return AskResponse(**{**result.__dict__, "citations": [asdict(c) for c in result.citations]})


@app.get("/api/ask/stream")
async def ask_stream(
    question: str = Query(..., min_length=1, max_length=2000),
    session_id: str | None = None,
    role: str = "public",
    domain: str | None = None,
):
    """SSE 流式接口：event 类型为 meta / citation / token / done / error。"""

    def event_stream():
        try:
            for evt in get_service().answer_stream(question, session_id, role, domain):
                yield f"event: {evt['type']}\ndata: {json.dumps(evt, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            logger.exception("SSE 流异常")
            yield f"event: error\ndata: {json.dumps({'type':'error','message':str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.websocket("/ws/ask")
async def ws_ask(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            raw = await ws.receive_text()
            payload = json.loads(raw)
            question = (payload.get("question") or "").strip()
            session_id = payload.get("session_id")
            role = payload.get("role", "public")
            domain = payload.get("domain")
            if not question:
                await ws.send_json({"type": "error", "message": "question 不能为空"})
                continue
            started = time.perf_counter()
            for evt in get_service().answer_stream(question, session_id, role, domain):
                await ws.send_json(evt)
            logger.info("WS 完成，耗时 %.0fms", (time.perf_counter() - started) * 1000)
    except WebSocketDisconnect:
        logger.info("WebSocket 客户端断开")
    except Exception as exc:  # noqa: BLE001
        logger.exception("WebSocket 异常")
        try:
            await ws.send_json({"type": "error", "message": str(exc)})
        finally:
            await ws.close()


@app.get("/api/stats")
async def stats():
    return {
        "collections": get_service().router.store.stats(),
        "faq_count": len(get_service().faq._questions),
        "cache_alive": get_service().cache.ping(),
    }
