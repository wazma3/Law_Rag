"""基线压测：测首 token 延迟、总耗时、缓存命中率。

结果写入 data/eval/latency_report.json，供文档引用。
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services.qa_service import QAService

CASES = [
    "公司不交社保，员工能主张什么权利？",           # FAQ 命中
    "试用期被辞退有没有补偿？",                     # FAQ 命中
    "民间借贷利率超过多少算高利贷？",               # FAQ 命中
    "离婚时婚前买的房子怎么分割？",                 # FAQ 命中
    "用人单位未缴社保并要求员工签自愿放弃声明，该声明是否有效？",  # RAG
    "合同里约定'最终解释权归甲方'这类条款有效吗？",               # RAG
    "员工在试用期内被调岗降薪，能否主张被迫离职？",               # RAG
    "借款合同没有约定利息，出借人还能要求支付利息吗？",           # RAG
]


def measure(svc: QAService, question: str, role: str = "partner") -> dict:
    """role 默认 partner：基线在行级权限改造前是全库可见，保持数字可比。"""
    t0 = time.perf_counter()
    first = None
    tokens = []
    meta = {}
    for evt in svc.answer_stream(question, role=role):
        if evt["type"] == "meta":
            meta = evt
        elif evt["type"] == "token":
            if first is None:
                first = time.perf_counter() - t0
            tokens.append(evt["content"])
    total = time.perf_counter() - t0
    return {
        "question": question,
        "source": meta.get("source"),
        "intent": meta.get("intent"),
        "strategy": meta.get("strategy"),
        "ttft_ms": round((first or total) * 1000),
        "total_ms": round(total * 1000),
        "chars": len("".join(tokens)),
    }


def main() -> None:
    svc = QAService()
    rows = [measure(svc, q) for q in CASES]

    # 第二遍：同批问题重放，用于观察缓存效果
    replay = [measure(svc, q) for q in CASES]

    rag = [r for r in rows if r["source"] == "rag"]
    cached = [r for r in replay if r["source"] in ("cache", "faq")]

    summary = {
        "cases": len(CASES),
        "first_pass": {
            "rag_ttft_ms_median": statistics.median([r["ttft_ms"] for r in rag]) if rag else None,
            "rag_total_ms_median": statistics.median([r["total_ms"] for r in rag]) if rag else None,
            "cache_total_ms_median": statistics.median(
                [r["total_ms"] for r in rows if r["source"] in ("cache", "faq")]
            ) or None,
        },
        "replay": {
            "hit_rate": round(len(cached) / len(replay), 3),
            "total_ms_median": statistics.median([r["total_ms"] for r in replay]),
        },
        "rows": rows,
        "replay_rows": replay,
    }

    out = ROOT / "data" / "eval" / "latency_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary["first_pass"], ensure_ascii=False, indent=2))
    print(json.dumps(summary["replay"], ensure_ascii=False, indent=2))
    for r in rows:
        print(f"{r['source']:7s} TTFT={r['ttft_ms']:>5}ms total={r['total_ms']:>5}ms "
              f"chars={r['chars']:>3} {r['question'][:28]}")


if __name__ == "__main__":
    main()
