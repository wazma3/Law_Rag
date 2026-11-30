"""问答编排：问候 → 三级缓存 → 意图路由 → 检索 → 生成 → 回写。

对外暴露两个接口：
- answer()          同步，返回结构化结果（含引用）
- answer_stream()   流式，逐 token 产出事件
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Generator

from langchain_core.documents import Document

from app.core.access import normalize_role, visible_levels
from app.core.config import settings
from app.core.logging import logger
from app.llm.prompts import ANSWER_PROMPT, build_context, build_history
from app.llm.provider import get_llm
from app.retrieval.router import QueryRouter
from app.retrieval.vector_store import LegalVectorStore
from app.services.cache import MySQLFAQ, RedisCache, match_greeting
from app.services.semantic_cache import SemanticCache

DOMAIN_LABEL = {"law": "法律法规", "case": "裁判文书", "contract": "合同模板", "faq": "实务问答"}


@dataclass
class Citation:
    index: int
    domain: str
    title: str
    article_no: str = ""
    case_no: str = ""
    effective_date: str = ""
    snippet: str = ""
    score: float = 0.0


@dataclass
class AnswerResult:
    answer: str
    session_id: str
    intent: str = ""
    strategy: str = ""
    source: str = "rag"          # greeting | cache | faq | rag
    cached: bool = False
    role: str = "public"
    citations: list[Citation] = field(default_factory=list)
    latency_ms: int = 0


class QAService:
    def __init__(self) -> None:
        self.router = QueryRouter(LegalVectorStore())
        self.cache = RedisCache()
        # 语义缓存复用精确缓存的 Redis 连接（角色隔离在 key 里）
        self.semantic = SemanticCache(client=self.cache.client)
        self.faq = MySQLFAQ()
        self.llm = get_llm()
        try:
            self.faq.ensure_schema()
            self.faq.reload()
        except Exception as exc:  # noqa: BLE001
            logger.warning("MySQL 初始化失败，FAQ 通道降级: %s", exc)

    # ------------------------------------------------------------ 引用
    @staticmethod
    def _to_citations(docs: list[Document]) -> list[Citation]:
        citations = []
        for i, doc in enumerate(docs[: settings.MAX_CITATIONS], start=1):
            meta = doc.metadata
            citations.append(
                Citation(
                    index=i,
                    domain=DOMAIN_LABEL.get(meta.get("domain", ""), meta.get("domain", "")),
                    title=meta.get("doc_title") or meta.get("file_name", ""),
                    # 合同没有「第X条」，用条款编号（如 8.1）兜底，保证引用可定位
                    article_no=meta.get("article_no") or meta.get("clause_no", ""),
                    case_no=meta.get("case_no", ""),
                    effective_date=meta.get("effective_date", ""),
                    snippet=doc.page_content.strip()[:180],
                    score=round(float(meta.get("rerank_score", meta.get("score", 0.0))), 4),
                )
            )
        return citations

    # ------------------------------------------------------------ 缓存/历史
    @staticmethod
    def _payload(result: AnswerResult) -> dict:
        """缓存与落库共用的可序列化结构。"""
        return {
            "answer": result.answer,
            "intent": result.intent,
            "strategy": result.strategy,
            "citations": [asdict(c) for c in result.citations],
        }

    @classmethod
    def _cached_result(cls, payload: dict, session_id: str, role: str,
                       latency_ms: int) -> AnswerResult:
        return AnswerResult(
            answer=payload["answer"], session_id=session_id,
            intent=payload.get("intent", ""), strategy=payload.get("strategy", ""),
            source="cache", cached=True, role=role,
            citations=[Citation(**c) for c in payload.get("citations", [])],
            latency_ms=latency_ms,
        )

    def _history(self, session_id: str | None) -> list[dict]:
        """取会话历史；MySQL 故障时降级为「无历史」，不阻断问答。"""
        if not session_id:
            return []
        try:
            return self.faq.get_history(session_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("读取会话历史失败，按无历史处理: %s", exc)
            return []

    # ------------------------------------------------------------ 同步
    def answer(
        self, question: str, session_id: str | None = None, role: str = "public",
        domain: str | None = None,
    ) -> AnswerResult:
        t0 = time.perf_counter()
        requested_session = session_id
        session_id = session_id or str(uuid.uuid4())
        question = question.strip()
        role = normalize_role(role)

        greeting = match_greeting(question)
        if greeting:
            return AnswerResult(greeting, session_id, source="greeting", role=role,
                                latency_ms=int((time.perf_counter() - t0) * 1000))

        cached = self.cache.get(role, question)
        if cached:
            return self._cached_result(
                cached, session_id, role, int((time.perf_counter() - t0) * 1000),
            )

        faq_answer, confidence = self.faq.search(question)
        if faq_answer:
            result = AnswerResult(faq_answer, session_id, source="faq", cached=True, role=role,
                                  latency_ms=int((time.perf_counter() - t0) * 1000))
            self._persist(session_id, question, result, role)
            return result

        semantic = self.semantic.get(role, question)
        if semantic:
            result = self._cached_result(
                semantic, session_id, role, int((time.perf_counter() - t0) * 1000),
            )
            # L3 命中回填 L1，并记录会话，下次同问句直接走 Redis
            self._persist(session_id, question, result, role)
            return result

        history = self._history(requested_session)
        route = self.router.route(
            question, domain_hint=domain, access_levels=visible_levels(role),
        )
        prompt = ANSWER_PROMPT.format(
            context=build_context(route.docs),
            history=build_history(history),
            question=question,
        )
        llm_ok = True
        try:
            answer = self.llm.invoke(prompt).content.strip()
        except Exception as exc:  # noqa: BLE001
            llm_ok = False
            logger.error("LLM 生成失败: %s", exc)
            answer = f"当前服务繁忙，请稍后重试，或致电 {settings.SERVICE_HOTLINE}。"

        result = AnswerResult(
            answer=answer, session_id=session_id, intent=route.intent,
            strategy=route.strategy, role=role,
            citations=self._to_citations(route.docs),
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
        self._persist(session_id, question, result, role)
        if llm_ok and answer:
            self.semantic.set(role, question, self._payload(result))
        return result

    # ------------------------------------------------------------ 流式
    def answer_stream(
        self, question: str, session_id: str | None = None, role: str = "public",
        domain: str | None = None,
    ) -> Generator[dict, None, None]:
        """产出事件：meta / token / citation / done / error。"""
        t0 = time.perf_counter()
        requested_session = session_id
        session_id = session_id or str(uuid.uuid4())
        question = question.strip()
        role = normalize_role(role)

        greeting = match_greeting(question)
        if greeting:
            yield {"type": "meta", "session_id": session_id, "source": "greeting",
                   "role": role, "visible_levels": visible_levels(role)}
            yield {"type": "token", "content": greeting}
            yield {"type": "done", "latency_ms": int((time.perf_counter() - t0) * 1000)}
            return

        cached = self.cache.get(role, question)
        if cached:
            yield {"type": "meta", "session_id": session_id, "source": "cache", "cached": True,
                   "intent": cached.get("intent", ""), "strategy": cached.get("strategy", ""),
                   "role": role, "visible_levels": visible_levels(role)}
            yield {"type": "token", "content": cached["answer"]}
            for c in cached.get("citations", []):
                yield {"type": "citation", "data": c}
            yield {"type": "done", "latency_ms": int((time.perf_counter() - t0) * 1000)}
            return

        faq_answer, _ = self.faq.search(question)
        if faq_answer:
            yield {"type": "meta", "session_id": session_id, "source": "faq", "cached": True,
                   "role": role, "visible_levels": visible_levels(role)}
            yield {"type": "token", "content": faq_answer}
            result = AnswerResult(faq_answer, session_id, source="faq", cached=True, role=role)
            self._persist(session_id, question, result, role)
            yield {"type": "done", "latency_ms": int((time.perf_counter() - t0) * 1000)}
            return

        semantic = self.semantic.get(role, question)
        if semantic:
            yield {"type": "meta", "session_id": session_id, "source": "cache", "cached": True,
                   "intent": semantic.get("intent", ""), "strategy": semantic.get("strategy", ""),
                   "role": role, "visible_levels": visible_levels(role)}
            yield {"type": "token", "content": semantic["answer"]}
            for c in semantic.get("citations", []):
                yield {"type": "citation", "data": c}
            result = self._cached_result(
                semantic, session_id, role, int((time.perf_counter() - t0) * 1000),
            )
            self._persist(session_id, question, result, role)
            yield {"type": "done", "latency_ms": result.latency_ms,
                   "intent": result.intent, "strategy": result.strategy}
            return

        history = self._history(requested_session)
        route = self.router.route(
            question, domain_hint=domain, access_levels=visible_levels(role),
        )
        yield {
            "type": "meta", "session_id": session_id, "source": "rag",
            "intent": route.intent, "strategy": route.strategy,
            "domains": route.domains, "retrieval_ms": route.latency_ms,
            "role": role, "visible_levels": visible_levels(role),
        }

        citations = self._to_citations(route.docs)
        for c in citations:
            yield {"type": "citation", "data": asdict(c)}

        prompt = ANSWER_PROMPT.format(
            context=build_context(route.docs),
            history=build_history(history),
            question=question,
        )
        collected: list[str] = []
        stream_ok = True
        try:
            for chunk in self.llm.stream(prompt):
                text = getattr(chunk, "content", "")
                if text:
                    collected.append(text)
                    yield {"type": "token", "content": text}
        except Exception as exc:  # noqa: BLE001
            stream_ok = False
            logger.error("流式生成失败: %s", exc)
            fallback = f"当前服务繁忙，请稍后重试，或致电 {settings.SERVICE_HOTLINE}。"
            collected.append(fallback)
            yield {"type": "token", "content": fallback}

        answer = "".join(collected).strip()
        result = AnswerResult(
            answer=answer, session_id=session_id, intent=route.intent,
            strategy=route.strategy, role=role, citations=citations,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
        self._persist(session_id, question, result, role)
        if stream_ok and answer:
            self.semantic.set(role, question, self._payload(result))
        yield {"type": "done", "latency_ms": result.latency_ms,
               "intent": route.intent, "strategy": route.strategy}

    # ------------------------------------------------------------ 内部
    def _persist(self, session_id: str, question: str, result: AnswerResult, role: str) -> None:
        payload = self._payload(result)
        self.cache.set(role, question, payload)
        try:
            self.faq.append_message(session_id, "user", question, result.intent)
            self.faq.append_message(session_id, "assistant", result.answer, result.intent)
        except Exception as exc:  # noqa: BLE001
            logger.warning("会话落库失败: %s", exc)
