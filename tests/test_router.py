"""意图路由：规则分类与「业务域」选择（不加载模型、不连 Milvus）。"""
from __future__ import annotations

from types import SimpleNamespace

from langchain_core.documents import Document

from app.retrieval.router import QueryRouter


class FakeStore:
    """记录每次检索的 (domain, query)，rerank 原样返回。"""

    def __init__(self) -> None:
        self.searches: list[tuple[str, str]] = []

    def hybrid_search(self, domain, query, k=None, access_levels=None):
        self.searches.append((domain, query))
        return [SimpleNamespace(page_content=f"{domain}:{query}", metadata={"domain": domain})]

    def rerank(self, query, docs, top_m=4):
        return docs[:top_m]


class FakeLLM:
    """只处理改写类 prompt；意图分类不应走到这里（所有用例都命中规则）。"""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def invoke(self, prompt, max_tokens=None):
        self.prompts.append(prompt)
        if "拆成 2-4 个独立子问题" in prompt:
            body = "子问题一\n子问题二"
        elif "改写成一句规范" in prompt:
            body = prompt.split("原问题：", 1)[-1]
        else:
            body = "假设性分析"
        return SimpleNamespace(content=body)


def make_router() -> QueryRouter:
    router = QueryRouter.__new__(QueryRouter)   # 绕过 __init__ 的建连
    router.store = FakeStore()
    router.llm = FakeLLM()
    return router


def classify(query: str) -> str:
    for pattern, intent in QueryRouter._RULES:
        if pattern.search(query):
            return intent
    return "(回落 LLM)"


def test_rule_classification_boundaries():
    assert classify("工伤认定需要准备哪些材料？") == "实务操作"
    assert classify("工伤认定多久能下来？") == "实务操作"
    assert classify("公司不交社保，员工能主张什么权利？") == "法条查询"
    # 「时效是多久」问的是法定期限，应查法规而不是走流程类
    assert classify("普通诉讼时效期间是多久？") == "法条查询"
    assert classify("劳动仲裁的时效是多久？") == "法条查询"
    assert classify("合同违约金约定过高可以调整吗？") == "法条查询"


def test_golden_set_is_fully_covered_by_rules():
    """RAGAS 评估问题不应回落 LLM 分类（每条多 ~5.5s，且结果不可复现）。"""
    from app.eval.ragas_eval import GOLDEN_CASES

    uncovered = [c["question"] for c in GOLDEN_CASES if classify(c["question"]) == "(回落 LLM)"]
    assert uncovered == []


def test_law_intent_searches_law_only():
    # 判例库扩容后，法条问题补判例会引入无关判例，挤掉法条
    router = make_router()
    result = router.route("公司不交社保，员工能主张什么权利？")

    assert result.intent == "法条查询"
    assert result.domains == ["law"]


def test_case_analysis_searches_case_and_law():
    router = make_router()
    result = router.route("类似案子法院一般怎么判？")

    assert result.intent == "案例分析"
    assert result.domains == ["case", "law"]


def test_procedural_question_searches_faq_and_law():
    # FAQ 只有少量标准问答，单靠它会让纯法条问题落空（扩语料评估时发现）
    router = make_router()
    result = router.route("工伤认定需要准备哪些材料？")

    assert result.intent == "实务操作"
    assert result.domains == ["faq", "law"]
    assert {domain for domain, _ in router.store.searches} == {"faq", "law"}


def test_chat_intent_stays_on_faq_only():
    router = make_router()
    result = router.route("谢谢")

    assert result.intent == "闲聊"
    assert result.domains == ["faq"]


def test_domain_hint_overrides_intent_domains():
    router = make_router()
    result = router.route("普通诉讼时效期间是多久？", domain_hint="contract")

    assert result.domains == ["contract"]


class QuotaStore(FakeStore):
    """每个域都返回 5 条，用于验证跨域配额。"""

    def hybrid_search(self, domain, query, k=None, access_levels=None):
        self.searches.append((domain, query))
        return [
            Document(page_content=f"{domain}-{i}", metadata={"domain": domain})
            for i in range(5)
        ]


def test_case_query_reserves_three_case_docs_before_law():
    # 用户明确要判例时，判例占 3 条、法条补 1 条
    router = make_router()
    router.store = QuotaStore()

    result = router.route("类似案子法院一般怎么判？")

    contents = [d.page_content for d in result.docs]
    assert len(contents) == 4
    assert contents[:3] == ["case-0", "case-1", "case-2"]
    assert contents[3] == "law-0"


def test_procedural_query_splits_quota_between_faq_and_law():
    router = make_router()
    router.store = QuotaStore()

    result = router.route("工伤认定需要准备哪些材料？")

    contents = [d.page_content for d in result.docs]
    assert contents[:2] == ["faq-0", "faq-1"]
    assert contents[2:] == ["law-0", "law-1"]


def test_procedural_question_uses_backtrack_rewrite():
    # 实务操作走 backtrack 策略；这里验证「改写结果被用于检索」而不是改写质量
    router = make_router()
    router._rewrite = lambda query, mode: f"改写[{mode}]:{query}"

    result = router.route("工伤认定需要准备哪些材料？")

    assert result.strategy == "backtrack"
    assert result.rewrite == "改写[backtrack]:工伤认定需要准备哪些材料？"
    assert all("改写[backtrack]" in q for _, q in router.store.searches)


def test_fake_llm_is_not_used_for_rule_matched_intents():
    router = make_router()
    router.route("公司不交社保，员工能主张什么权利？")   # 法条查询 -> direct，无需改写

    assert router.llm.prompts == []
