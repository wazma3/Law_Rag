"""API 层集成测试：FastAPI TestClient + 假 QAService，不加载模型、不连数据库。

覆盖：
- REST /api/ask 的 role / domain / session_id 透传、AskResponse 序列化
  （citations 是 dataclass，此前引用数 >0 就 500 的回归）
- SSE /api/ask/stream 的事件结构、顺序、role 透传与异常兜底
- WS /ws/ask 的事件透传与空问题校验
- /api/meta、/api/session、/api/history 等不需要模型的路由
"""
from __future__ import annotations

import json
import uuid

import pytest
from fastapi.testclient import TestClient

import app.api.routes as routes
from app.services.qa_service import AnswerResult, Citation


# ------------------------------------------------------------------ fakes
class FakeFAQ:
    def __init__(self) -> None:
        self.history = [{"role": "user", "content": "你好"}]
        self.history_calls: list[tuple[str, int]] = []
        self.cleared: list[str] = []

    def get_history(self, session_id: str, limit: int = 5):
        self.history_calls.append((session_id, limit))
        return self.history

    def clear_history(self, session_id: str) -> None:
        self.cleared.append(session_id)


class FakeService:
    """只记录参数、回放预设事件；不触碰 Redis / MySQL / Milvus / LLM。"""

    def __init__(self, result: AnswerResult | None = None, events: list[dict] | None = None,
                 stream_error: str | None = None) -> None:
        self.result = result
        self.events = events or []
        self.stream_error = stream_error  # "before" / "mid"：在流首 / 流中抛异常
        self.calls: list[dict] = []
        self.faq = FakeFAQ()

    def answer(self, question, session_id=None, role="public", domain=None) -> AnswerResult:
        self.calls.append({"question": question, "session_id": session_id,
                           "role": role, "domain": domain})
        return self.result

    def answer_stream(self, question, session_id=None, role="public", domain=None):
        self.calls.append({"question": question, "session_id": session_id,
                           "role": role, "domain": domain})
        if self.stream_error == "before":
            raise RuntimeError("boom-before")
        for evt in self.events:
            yield evt
        if self.stream_error == "mid":
            raise RuntimeError("boom-mid")


def make_client(monkeypatch, service: FakeService | None = None) -> TestClient:
    if service is not None:
        monkeypatch.setattr(routes, "get_service", lambda: service)
    return TestClient(routes.app)


def parse_sse(text: str) -> list[tuple[str, dict]]:
    """把 `event: x\\ndata: {...}\\n\\n` 解析成 [(event, data)]。"""
    events = []
    for block in text.strip().split("\n\n"):
        name = data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        assert name is not None and data is not None, f"非法 SSE 块: {block!r}"
        events.append((name, data))
    return events


def sample_result() -> AnswerResult:
    return AnswerResult(
        answer="根据《民法典》第五百七十七条……",
        session_id="sess-1",
        intent="合同审查",
        strategy="contract",
        source="rag",
        role="partner",
        citations=[
            Citation(index=1, domain="合同模板", title="采购合同模板",
                     effective_date="2021-01-01", snippet="违约责任……", score=0.8123),
            Citation(index=2, domain="法律法规", title="中华人民共和国民法典",
                     article_no="第五百七十七条", effective_date="2021-01-01",
                     snippet="当事人一方不履行合同义务……", score=0.7777),
        ],
        latency_ms=123,
    )


SSE_EVENTS = [
    {"type": "meta", "session_id": "sess-2", "source": "rag", "intent": "法条查询",
     "strategy": "law", "domains": ["law"], "retrieval_ms": 12,
     "role": "partner", "visible_levels": ["public", "intern", "partner"]},
    {"type": "citation", "data": {"index": 1, "domain": "法律法规", "title": "民法典",
                                  "article_no": "第五百七十七条", "case_no": "",
                                  "effective_date": "2021-01-01",
                                  "snippet": "当事人一方不履行合同义务……", "score": 0.9}},
    {"type": "token", "content": "根据"},
    {"type": "token", "content": "《民法典》"},
    {"type": "done", "latency_ms": 456, "intent": "法条查询", "strategy": "law"},
]


# ------------------------------------------------------------------ REST
def test_ask_passes_params_and_serializes_citations(monkeypatch):
    service = FakeService(result=sample_result())
    client = make_client(monkeypatch, service)

    resp = client.post("/api/ask", json={
        "question": "采购合同的违约责任条款有什么风险",
        "session_id": "sess-1",
        "role": "partner",
        "domain": "contract",
    })

    assert resp.status_code == 200
    body = resp.json()

    # 回归：citations 是 dataclass，Pydantic v2 不会自动转换；此前引用数 >0 时 500
    assert body["citations"] == [
        {"index": 1, "domain": "合同模板", "title": "采购合同模板", "article_no": "",
         "case_no": "", "effective_date": "2021-01-01", "snippet": "违约责任……",
         "score": 0.8123},
        {"index": 2, "domain": "法律法规", "title": "中华人民共和国民法典",
         "article_no": "第五百七十七条", "case_no": "", "effective_date": "2021-01-01",
         "snippet": "当事人一方不履行合同义务……", "score": 0.7777},
    ]
    assert body["answer"] == "根据《民法典》第五百七十七条……"
    assert body["role"] == "partner"
    assert body["intent"] == "合同审查"
    assert body["strategy"] == "contract"
    assert body["source"] == "rag"
    assert body["latency_ms"] == 123

    # 参数逐项透传（role 归一化在 QAService，API 层原样转发）
    assert service.calls == [{
        "question": "采购合同的违约责任条款有什么风险",
        "session_id": "sess-1", "role": "partner", "domain": "contract",
    }]


def test_ask_defaults_to_public_role_and_no_session(monkeypatch):
    service = FakeService(result=AnswerResult("你好", "sess-x", source="greeting"))
    client = make_client(monkeypatch, service)

    resp = client.post("/api/ask", json={"question": "你好"})

    assert resp.status_code == 200
    assert resp.json()["citations"] == []  # 空引用也必须正常序列化
    assert service.calls[0]["role"] == "public"
    assert service.calls[0]["session_id"] is None
    assert service.calls[0]["domain"] is None


@pytest.mark.parametrize("payload", [
    {},
    {"question": ""},
    {"question": "x" * 2001},
])
def test_ask_rejects_invalid_question(monkeypatch, payload):
    service = FakeService(result=sample_result())
    client = make_client(monkeypatch, service)

    resp = client.post("/api/ask", json=payload)

    assert resp.status_code == 422
    assert service.calls == []


# ------------------------------------------------------------------ SSE
def test_sse_event_structure_and_role_passthrough(monkeypatch):
    service = FakeService(events=SSE_EVENTS)
    client = make_client(monkeypatch, service)

    resp = client.get("/api/ask/stream", params={
        "question": "合同违约怎么赔",
        "session_id": "sess-2",
        "role": "partner",
        "domain": "law",
    })

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.headers["x-accel-buffering"] == "no"

    parsed = parse_sse(resp.text)
    assert [name for name, _ in parsed] == ["meta", "citation", "token", "token", "done"]
    # 事件名与 data.type 必须一致，前端靠 event 字段分发、靠 data.type 兜底
    assert all(data["type"] == name for name, data in parsed)

    meta = parsed[0][1]
    assert meta["session_id"] == "sess-2"
    assert meta["role"] == "partner"
    assert meta["visible_levels"] == ["public", "intern", "partner"]
    assert meta["intent"] == "法条查询"

    citation = parsed[1][1]["data"]
    assert citation["effective_date"] == "2021-01-01"
    assert citation["article_no"] == "第五百七十七条"

    assert "".join(d["content"] for n, d in parsed if n == "token") == "根据《民法典》"
    assert parsed[-1][1]["latency_ms"] == 456

    assert service.calls[0]["role"] == "partner"
    assert service.calls[0]["domain"] == "law"


def test_sse_role_defaults_to_public(monkeypatch):
    service = FakeService(events=[{"type": "done", "latency_ms": 1}])
    client = make_client(monkeypatch, service)

    resp = client.get("/api/ask/stream", params={"question": "你好"})

    assert resp.status_code == 200
    assert service.calls[0]["role"] == "public"
    assert parse_sse(resp.text)[0][0] == "done"


def test_sse_error_event_when_stream_raises_in_the_middle(monkeypatch):
    service = FakeService(
        events=[{"type": "meta", "session_id": "s", "source": "rag"},
                {"type": "token", "content": "半截"}],
        stream_error="mid",
    )
    client = make_client(monkeypatch, service)

    resp = client.get("/api/ask/stream", params={"question": "触发异常"})

    assert resp.status_code == 200  # 响应头已发出，错误走事件而不是 HTTP 状态
    parsed = parse_sse(resp.text)
    assert [name for name, _ in parsed] == ["meta", "token", "error"]
    assert parsed[-1][1]["type"] == "error"
    assert parsed[-1][1]["message"] == "boom-mid"


def test_sse_error_event_when_stream_raises_before_first_yield(monkeypatch):
    service = FakeService(stream_error="before")
    client = make_client(monkeypatch, service)

    resp = client.get("/api/ask/stream", params={"question": "触发异常"})

    assert resp.status_code == 200
    parsed = parse_sse(resp.text)
    assert [name for name, _ in parsed] == ["error"]
    assert parsed[0][1]["message"] == "boom-before"


def test_sse_rejects_missing_question(monkeypatch):
    service = FakeService()
    client = make_client(monkeypatch, service)

    assert client.get("/api/ask/stream").status_code == 422
    assert service.calls == []


# ------------------------------------------------------------------ WS
def test_ws_streams_events_and_passes_role(monkeypatch):
    service = FakeService(events=[
        {"type": "meta", "session_id": "sess-ws", "source": "rag", "role": "intern"},
        {"type": "token", "content": "答"},
        {"type": "done", "latency_ms": 1},
    ])
    client = make_client(monkeypatch, service)

    with client.websocket_connect("/ws/ask") as ws:
        ws.send_json({"question": "社保能主张什么", "session_id": "sess-ws", "role": "intern"})
        got = [ws.receive_json() for _ in range(3)]

    assert [e["type"] for e in got] == ["meta", "token", "done"]
    assert got[0]["role"] == "intern"
    assert service.calls[0] == {"question": "社保能主张什么", "session_id": "sess-ws",
                                "role": "intern", "domain": None}


def test_ws_rejects_empty_question(monkeypatch):
    service = FakeService()
    client = make_client(monkeypatch, service)

    with client.websocket_connect("/ws/ask") as ws:
        ws.send_json({"question": "   "})
        msg = ws.receive_json()

    assert msg["type"] == "error"
    assert service.calls == []


# ------------------------------------------------------------------ 其余路由
def test_meta_exposes_roles_with_visible_levels(monkeypatch):
    client = make_client(monkeypatch)

    resp = client.get("/api/meta")

    assert resp.status_code == 200
    roles = {r["key"]: r["levels"] for r in resp.json()["roles"]}
    assert roles == {
        "public": ["public"],
        "intern": ["public", "intern"],
        "partner": ["public", "intern", "partner"],
    }


def test_create_session_returns_uuid(monkeypatch):
    client = make_client(monkeypatch)

    resp = client.post("/api/session")

    assert resp.status_code == 200
    uuid.UUID(resp.json()["session_id"])  # 不合法会抛 ValueError


def test_history_get_and_delete_delegate_to_faq(monkeypatch):
    service = FakeService()
    client = make_client(monkeypatch, service)

    resp = client.get("/api/history/sess-1", params={"limit": 3})
    assert resp.status_code == 200
    assert resp.json() == {"session_id": "sess-1", "history": service.faq.history}
    assert service.faq.history_calls == [("sess-1", 3)]

    resp = client.delete("/api/history/sess-1")
    assert resp.status_code == 200
    assert resp.json() == {"status": "success"}
    assert service.faq.cleared == ["sess-1"]


def test_history_limit_validation(monkeypatch):
    service = FakeService()
    client = make_client(monkeypatch, service)

    client.get("/api/history/sess-1")  # 默认 limit=5
    assert service.faq.history_calls == [("sess-1", 5)]

    assert client.get("/api/history/sess-1", params={"limit": 0}).status_code == 422
    assert client.get("/api/history/sess-1", params={"limit": 21}).status_code == 422
