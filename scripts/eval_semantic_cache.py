"""语义缓存离线评估：阈值扫描 + 安全阀效果（不调 LLM、不写 Redis）。

用法：
    python scripts/eval_semantic_cache.py
    python scripts/eval_semantic_cache.py --thresholds 0.90,0.93,0.95,0.97
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from app.core.config import settings
from app.retrieval.vector_store import get_embedder
from app.services.semantic_cache import is_cacheable, is_consistent

DEFAULT_CASES = settings.ROOT / "data" / "eval" / "semantic_cache_cases.jsonl"
DEFAULT_OUT = settings.ROOT / "data" / "eval" / "semantic_cache_report.json"
DEFAULT_THRESHOLDS = [0.85, 0.90, 0.93, 0.95, 0.97, 0.98]


def load_cases(path: Path) -> list[dict]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def embed_texts(embedder, texts: list[str]) -> dict[str, np.ndarray]:
    """去重后整批编码，并做 L2 归一化（点积即余弦）。"""
    unique = list(dict.fromkeys(texts))
    dense = np.asarray(embedder(unique)["dense"], dtype=np.float32)
    dense = dense / np.clip(np.linalg.norm(dense, axis=1, keepdims=True), 1e-12, None)
    return {text: vec for text, vec in zip(unique, dense)}


def evaluate(cases: list[dict], vectors: dict[str, np.ndarray], thresholds: list[float]):
    rows = []
    for case in cases:
        a, b = case["a"], case["b"]
        sim = float(vectors[a] @ vectors[b])
        rows.append({
            **case,
            "similarity": round(sim, 4),
            # 生产链路：A 写入前、B 查询前都会判断；任一含法条编号则整对跳过
            "skipped": not (is_cacheable(a) and is_cacheable(b)),
            "consistent": is_consistent(b, a),
        })

    positives = [r for r in rows if r["expect_hit"]]
    negatives = [r for r in rows if not r["expect_hit"]]
    sweep = []
    for t in thresholds:
        def raw_hit(r):
            return (not r["skipped"]) and r["similarity"] >= t

        def final_hit(r):
            return raw_hit(r) and r["consistent"]

        pos_raw = sum(raw_hit(r) for r in positives)
        pos_final = sum(final_hit(r) for r in positives)
        neg_raw = sum(raw_hit(r) for r in negatives)
        neg_final = sum(final_hit(r) for r in negatives)
        sweep.append({
            "threshold": t,
            "positives": len(positives),
            "pos_raw_hits": pos_raw,
            "pos_final_hits": pos_final,
            "pos_raw_rate": round(pos_raw / len(positives), 3) if positives else None,
            "pos_final_rate": round(pos_final / len(positives), 3) if positives else None,
            "negatives": len(negatives),
            "neg_raw_false_hits": neg_raw,
            "neg_final_false_hits": neg_final,
            "neg_raw_rate": round(neg_raw / len(negatives), 3) if negatives else None,
            "neg_final_rate": round(neg_final / len(negatives), 3) if negatives else None,
        })
    return rows, sweep


def print_table(rows: list[dict], threshold: float) -> None:
    print(f"\n逐条结果（threshold={threshold}）")
    print(f"{'id':<8} {'kind':<12} {'sim':>7} {'skip':>4} {'cons':>4} {'want':>4} {'hit':>4}  status")
    print("-" * 70)
    for r in rows:
        hit = (not r["skipped"]) and r["similarity"] >= threshold and r["consistent"]
        status = "OK" if hit == r["expect_hit"] else "FAIL"
        print(
            f"{r['id']:<8} {r['kind']:<12} {r['similarity']:>7.4f} "
            f"{'Y' if r['skipped'] else '-':>4} {'Y' if r['consistent'] else 'N':>4} "
            f"{'Y' if r['expect_hit'] else 'N':>4} {'Y' if hit else 'N':>4}  {status}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="语义缓存阈值与安全阀评估")
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    parser.add_argument(
        "--thresholds", default="",
        help="逗号分隔，默认 0.85,0.90,0.93,0.95,0.97,0.98",
    )
    args = parser.parse_args()

    thresholds = (
        [float(x) for x in args.thresholds.split(",") if x.strip()]
        if args.thresholds else DEFAULT_THRESHOLDS
    )
    cases = load_cases(Path(args.cases))
    embedder = get_embedder()
    vectors = embed_texts(embedder, [c[k] for c in cases for k in ("a", "b")])
    rows, sweep = evaluate(cases, vectors, thresholds)

    primary = settings.SEMANTIC_THRESHOLD
    print_table(rows, primary)

    print("\n阈值扫描（raw = 只看相似度；final = 再叠加否定/数量/法条号安全阀）")
    print(f"{'threshold':>9} {'pos_final':>16} {'neg_raw':>12} {'neg_final':>12}")
    for row in sweep:
        print(
            f"{row['threshold']:>9.2f} "
            f"{row['pos_final_hits']:>7}/{row['positives']:<4} "
            f"{row['neg_raw_false_hits']:>5}/{row['negatives']:<5} "
            f"{row['neg_final_false_hits']:>5}/{row['negatives']:<5}"
        )

    report = {
        "cases_file": str(args.cases),
        "embedding_model": settings.EMBEDDING_MODEL_PATH,
        "primary_threshold": primary,
        "primary": next((s for s in sweep if s["threshold"] == primary), None),
        "sweep": sweep,
        "rows": rows,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入 {out}")


if __name__ == "__main__":
    main()
