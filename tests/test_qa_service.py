"""QAService 编排：非流式/流式的历史一致性、L3 语义缓存接入与降级。"""
from __future__ import annotations

from types import SimpleNamespace

from langchain_core.documents import Document

from app.services.qa_service import QAService

HISTORY = [{"question": "公司不交社保怎么办", "answer": "可以要求补缴或主张经济补偿。"}]
CITATION = {
    "index": 1, "domain": "法律法规", "title": "中华人民共和国民法典",
    "article_no": "第五百七十七条", "case_no": "", "effective_date": "2021-01-01",
    "snippet": "当事人一方不履行合同义务……", "score": 0.9,
}


class FakeCache:
    def __init__(self) -> None:
        self.data: dict[tuple[str, str], dict] = {}

    def get(self, role, question):
        return self.data.get((role, question))

    def set(self, role, question, payload):
        self.data[(role, question)] = payload


class FakeSemantic:
    def __init__(self, hit: dict | None = None) -> None:
        self.hit = hit
        self.gets: list[tuple[str, str]] = []
        self.sets: list[tuple[str, str, dict]] = []

    def get(self, role, question):
        self.gets.append((role, question))
        return self.hit

    def set(self, role, question, payload):
        self.sets.append((role, question, payload))


class FakeFAQ:
    def __init__(self, history=None, faq_answer=None, history_error=None) -> None:
        self.history = history or []
        self.faq_answer = faq_answer
        self.history_error = history_error
        self.history_calls: list[str] = []
        self.messages: list[tuple] = []

    def search(self, question):
        return (self.faq_answer, 0.9) if self.faq_answer else (None, 0.0)

    def get_history(self, session_id, limit=5):
        self.history_calls.append(session_id)
        if self.history_error:
            raise self.history_error
        return list(self.history)

    def append_message(self, session_id, role, content, intent=""):
        self.messages.append((session_id, role, content, intent))


class FakeRouter:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def route(self, question, domain_hint=None, access_levels=None):
        self.calls.append({"question": question, "domain": domain_hint,
                           "access_levels": access_levels})
        doc = Document(
            page_content="当事人一方不履行合同义务……",
            metadata={"domain": "law", "file_name": "中华人民共和国民法典",
                      "article_no": "第五百七十七条", "effective_date": "2021-01-01",
                      "score": 0.9},
        )
        return SimpleNamespace(docs=[doc], intent="法条查询", strategy="direct",
                               latency_ms=5, domains=["law"])


class FakeLLM:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.prompts: list[str] = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("llm down")
        return SimpleNamespace(content="  生成答案  ")

    def stream(self, prompt):
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("llm down")
        yield SimpleNamespace(content="生成")
        yield SimpleNamespace(content="答案")


def make_service(cache=None, faq=None, router=None, llm=None, semantic=None) -> QAService:
    """绕过 __init__（不连 Milvus/MySQL/Redis），只注入编排依赖。"""
    svc = QAService.__new__(QAService)
    svc.cache = cache or FakeCache()
    svc.faq = faq or FakeFAQ()
    svc.router = router or FakeRouter()
    svc.llm = llm or FakeLLM()
    svc.semantic = semantic or FakeSemantic()
    return svc


# ---------------------------------------------------------------- 非流式
def test_non_stream_prompt_contains_session_history():
    faq = FakeFAQ(history=HISTORY)
    llm = FakeLLM()
    svc = make_service(faq=faq, llm=llm)

    result = svc.answer("那试用期呢", session_id="s1")

    assert faq.history_calls == ["s1"]
    assert "用户：公司不交社保怎么办" in llm.prompts[0]
    assert "助手：可以要求补缴或主张经济补偿。" in llm.prompts[0]
    assert result.answer == "生成答案"


def test_non_stream_without_session_uses_no_history():
    faq = FakeFAQ(history=HISTORY)
    llm = FakeLLM()
    svc = make_service(faq=faq, llm=llm)

    svc.answer("那试用期呢")

    assert faq.history_calls == []
    assert "【对话历史】\n（无）" in llm.prompts[0]


def test_non_stream_history_failure_degrades_to_no_history():
    faq = FakeFAQ(history_error=RuntimeError("mysql down"))
    llm = FakeLLM()
    svc = make_service(faq=faq, llm=llm)

    result = svc.answer("那试用期呢", session_id="s1")

    assert "【对话历史】\n（无）" in llm.prompts[0]
    assert result.answer == "生成答案"


def test_non_stream_semantic_hit_skips_rag_and_promotes_to_l1():
    semantic = FakeSemantic(hit={"answer": "缓存答案", "intent": "法条查询",
                                 "strategy": "direct", "citations": [CITATION]})
    cache = FakeCache()
    router = FakeRouter()
    llm = FakeLLM()
    svc = make_service(cache=cache, router=router, llm=llm, semantic=semantic)

    result = svc.answer("试用期辞退有补偿吗", session_id="s1", role="PARTNER")

    assert result.source == "cache"
    assert result.cached is True
    assert result.answer == "缓存答案"
    assert result.role == "partner"
    assert result.citations[0].article_no == "第五百七十七条"
    assert llm.prompts == [] and router.calls == []       # 没进检索/LLM
    assert semantic.gets == [("partner", "试用期辞退有补偿吗")]
    assert ("partner", "试用期辞退有补偿吗") in cache.data  # L3 回填 L1
    assert len(svc.faq.messages) == 2                       # 仍然记录会话


def test_non_stream_rag_answer_is_written_to_semantic_cache():
    semantic = FakeSemantic()
    svc = make_service(semantic=semantic)

    result = svc.answer("合同违约怎么赔", role="intern")

    assert result.source == "rag"
    assert len(semantic.sets) == 1
    role, question, payload = semantic.sets[0]
    assert role == "intern" and question == "合同违约怎么赔"
    assert payload["answer"] == "生成答案"
    assert payload["citations"][0]["article_no"] == "第五百七十七条"


def test_non_stream_llm_failure_is_not_cached_semantically():
    semantic = FakeSemantic()
    llm = FakeLLM(fail=True)
    svc = make_service(llm=llm, semantic=semantic)

    result = svc.answer("合同违约怎么赔")

    assert "当前服务繁忙" in result.answer
    assert semantic.sets == []


# ---------------------------------------------------------------- 流式
def test_stream_prompt_contains_session_history():
    faq = FakeFAQ(history=HISTORY)
    llm = FakeLLM()
    svc = make_service(faq=faq, llm=llm)

    events = list(svc.answer_stream("那试用期呢", session_id="s1"))

    assert faq.history_calls == ["s1"]
    assert "用户：公司不交社保怎么办" in llm.prompts[0]
    assert [e["type"] for e in events] == ["meta", "citation", "token", "token", "done"]


def test_stream_history_failure_degrades_to_no_history():
    faq = FakeFAQ(history_error=RuntimeError("mysql down"))
    llm = FakeLLM()
    svc = make_service(faq=faq, llm=llm)

    list(svc.answer_stream("那试用期呢", session_id="s1"))

    assert "【对话历史】\n（无）" in llm.prompts[0]


def test_stream_semantic_hit_emits_cached_events():
    semantic = FakeSemantic(hit={"answer": "缓存答案", "intent": "法条查询",
                                 "strategy": "direct", "citations": [CITATION]})
    llm = FakeLLM()
    cache = FakeCache()
    svc = make_service(cache=cache, llm=llm, semantic=semantic)

    events = list(svc.answer_stream("试用期辞退有补偿吗", session_id="s1", role="intern"))

    assert [e["type"] for e in events] == ["meta", "token", "citation", "done"]
    assert events[0]["source"] == "cache"
    assert events[0]["cached"] is True
    assert events[0]["role"] == "intern"
    assert events[1]["content"] == "缓存答案"
    assert events[2]["data"]["article_no"] == "第五百七十七条"
    assert llm.prompts == []
    assert ("intern", "试用期辞退有补偿吗") in cache.data
    assert len(svc.faq.messages) == 2


def test_stream_rag_answer_is_written_to_semantic_cache():
    semantic = FakeSemantic()
    svc = make_service(semantic=semantic)

    list(svc.answer_stream("合同违约怎么赔", role="partner"))

    assert len(semantic.sets) == 1
    assert semantic.sets[0][0] == "partner"
    assert semantic.sets[0][2]["citations"][0]["article_no"] == "第五百七十七条"


def test_stream_llm_failure_is_not_cached_semantically():
    semantic = FakeSemantic()
    llm = FakeLLM(fail=True)
    svc = make_service(llm=llm, semantic=semantic)

    events = list(svc.answer_stream("合同违约怎么赔"))

    assert any("当前服务繁忙" in e.get("content", "") for e in events)
    assert semantic.sets == []
