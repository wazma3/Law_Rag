"""分阶段延迟拆解：测出 RAG 路径里每一步各占多少。

用法：
    python scripts/profile_stages.py

输出 data/eval/stage_profile.json，并打印中位数表。
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.llm.prompts import ANSWER_PROMPT, build_context
from app.retrieval.router import STRATEGY_BY_INTENT, QueryRouter
from app.retrieval.vector_store import LegalVectorStore
from app.services.cache import MySQLFAQ

# 全部用 FAQ 库里没有的问题，确保走完整 RAG
CASES = [
    "用人单位未缴社保并要求员工签自愿放弃声明，该声明是否有效？",
    "合同里约定'最终解释权归甲方'这类条款有效吗？",
    "员工在试用期内被调岗降薪，能否主张被迫离职？",
    "借款合同没有约定利息，出借人还能要求支付利息吗？",
    "用人单位单方降薪调岗，劳动者可以拒绝并解除合同吗？",
]


def main() -> None:
    store = LegalVectorStore()
    router = QueryRouter(store)
    faq = MySQLFAQ()
    faq.ensure_schema()
    faq.reload()
    llm = router.llm

    rows = []
    for q in CASES:
        stages: dict[str, float] = {}

        t = time.perf_counter()
        faq.search(q)                       # 确认会 miss（不计入 RAG 路径）
        stages["faq_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        intent = router.classify_intent(q)
        stages["intent_ms"] = (time.perf_counter() - t) * 1000

        strategy = STRATEGY_BY_INTENT.get(intent, "direct")

        # 策略改写（hyde/subquery/backtrack 才有）
        rewrite_ms = 0.0
        if strategy in ("hyde", "subquery", "backtrack"):
            t = time.perf_counter()
            router._rewrite(q, strategy)
            rewrite_ms = (time.perf_counter() - t) * 1000
        stages["rewrite_ms"] = rewrite_ms

        # 检索 + 重排（route 内部含两者，这里分开测）
        t = time.perf_counter()
        docs = store.hybrid_search("law", q, k=settings.RETRIEVAL_K)
        stages["retrieve_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        docs = store.rerank(q, docs, settings.CANDIDATE_M)
        stages["rerank_ms"] = (time.perf_counter() - t) * 1000

        # 生成：首 token 与完整生成分开测
        prompt = ANSWER_PROMPT.format(context=build_context(docs), history="（无）", question=q)
        t = time.perf_counter()
        first = None
        chunks = []
        for chunk in llm.stream(prompt):
            if first is None:
                first = (time.perf_counter() - t) * 1000
            if getattr(chunk, "content", ""):
                chunks.append(chunk.content)
        stages["llm_ttft_ms"] = first or 0.0
        stages["llm_total_ms"] = (time.perf_counter() - t) * 1000

        rows.append(
            {
                "question": q,
                "intent": intent,
                "strategy": strategy,
                "chars": len("".join(chunks)),
                **{k: round(v, 1) for k, v in stages.items()},
            }
        )
        print(f"{strategy:9s} intent={stages['intent_ms']:7.0f} rewrite={rewrite_ms:6.0f} "
              f"retr={stages['retrieve_ms']:6.0f} rerank={stages['rerank_ms']:6.0f} "
              f"ttft={stages['llm_ttft_ms']:6.0f} gen={stages['llm_total_ms']:6.0f} "
              f"| {q[:22]}")

    def med(key: str) -> float:
        return round(statistics.median([r[key] for r in rows]), 1)

    summary = {
        "cases": len(rows),
        "median_ms": {
            "faq_miss": med("faq_ms"),
            "intent": med("intent_ms"),
            "rewrite": med("rewrite_ms"),
            "retrieve": med("retrieve_ms"),
            "rerank": med("rerank_ms"),
            "llm_ttft": med("llm_ttft_ms"),
            "llm_total": med("llm_total_ms"),
        },
        "rows": rows,
    }
    out = ROOT / "data" / "eval" / "stage_profile.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n中位数（ms）：")
    for k, v in summary["median_ms"].items():
        print(f"  {k:12s} {v}")
    print(f"\n写入 {out}")


if __name__ == "__main__":
    main()
