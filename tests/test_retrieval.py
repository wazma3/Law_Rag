"""检索层：权限过滤表达式、rerank 与父块去重的顺序。"""
from types import SimpleNamespace

from langchain_core.documents import Document

import app.retrieval.vector_store as vs


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, texts):
        self.calls += 1
        sparse_row = SimpleNamespace(indices=[0], data=[1.0])
        return {"dense": [[0.1, 0.2]], "sparse": [sparse_row]}


class FakeClient:
    def __init__(self) -> None:
        self.exprs = None

    def hybrid_search(self, **kwargs):
        self.exprs = [req.expr for req in kwargs["reqs"]]
        return [[]]  # hits 为空，只关心表达式


def make_store() -> vs.LegalVectorStore:
    store = vs.LegalVectorStore.__new__(vs.LegalVectorStore)
    store.embedder = FakeEmbedder()
    store.client = FakeClient()
    return store


def test_filter_expr_includes_all_visible_levels():
    store = make_store()
    store.hybrid_search("law", "q", k=3, access_levels=["partner", "public", "intern"])

    assert store.client.exprs == [
        "access_level in ['intern', 'partner', 'public'] and repealed == false",
        "access_level in ['intern', 'partner', 'public'] and repealed == false",
    ]


def test_filter_expr_can_disable_repealed_filter():
    store = make_store()
    store.hybrid_search("law", "q", k=3, access_levels=["public"], filter_repealed=False)

    assert store.client.exprs[0] == "access_level in ['public']"


def test_none_access_levels_means_no_permission_filter():
    store = make_store()
    store.hybrid_search("law", "q", k=3, access_levels=None)

    assert store.client.exprs[0] == "repealed == false"


def test_empty_access_levels_fails_closed():
    store = make_store()
    docs = store.hybrid_search("law", "q", k=3, access_levels=[])

    assert docs == []
    assert store.client.exprs is None
    assert store.embedder.calls == 0  # 连向量化都不该发生


def test_access_level_is_sanitized():
    store = make_store()
    store.hybrid_search("law", "q", k=3, access_levels=["public' or id != '"])

    expr = store.client.exprs[0]
    assert expr.count("'") == 2  # 只保留包住取值的一对引号


def test_rerank_sorts_children_before_parent_dedup(monkeypatch):
    class FakeReranker:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, pairs):
            self.calls += 1
            return [0.1, 0.05, 0.9, 0.5]  # A1, A2, B1, C1

    reranker = FakeReranker()
    monkeypatch.setattr(vs, "get_reranker", lambda: reranker)

    def doc(pid: str, text: str) -> Document:
        return Document(
            page_content=text,
            metadata={"parent_id": pid, "parent_content": f"parent-{pid}"},
        )

    docs = [doc("p1", "A1"), doc("p1", "A2"), doc("p2", "B1"), doc("p3", "C1")]
    store = vs.LegalVectorStore.__new__(vs.LegalVectorStore)
    result = store.rerank("q", docs, top_m=4)

    # 若先去重（3 个父块 <= top_m），旧实现会短路掉 reranker
    assert reranker.calls == 1
    assert [d.metadata["parent_id"] for d in result] == ["p2", "p3", "p1"]
    assert [d.page_content for d in result] == ["parent-p2", "parent-p3", "parent-p1"]
