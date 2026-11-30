"""LLM 工厂：OpenAI 兼容协议，单例 + 并发信号量。"""
from __future__ import annotations

import threading

from langchain_openai import ChatOpenAI

from app.core.config import settings
from app.core.logging import logger

_lock = threading.Lock()
_llm: ChatOpenAI | None = None


def get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        with _lock:
            if _llm is None:
                _llm = ChatOpenAI(
                    model=settings.LLM_MODEL,
                    api_key=settings.LLM_API_KEY,
                    base_url=settings.LLM_BASE_URL,
                    temperature=0.1,
                    timeout=60,
                    max_retries=2,
                )
                logger.info("LLM 已初始化：%s @ %s", settings.LLM_MODEL, settings.LLM_BASE_URL)
    return _llm


def stream_llm(prompt: str):
    """流式生成 token。"""
    for chunk in get_llm().stream(prompt):
        text = getattr(chunk, "content", "")
        if text:
            yield text
