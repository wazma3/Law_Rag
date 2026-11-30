"""向 MySQL 灌入 FAQ 种子数据，并同步写入 FAQ 向量集合。

MySQL 的 FAQ 是「精确匹配层」，Milvus 的 faq 集合是「语义检索层」，
两边必须同一份数据，否则 L2 命中与向量召回会给出不一致的答案。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings
from app.core.logging import logger
from app.services.cache import MySQLFAQ


def main() -> None:
    parser = argparse.ArgumentParser(description="灌入 FAQ 到 MySQL 与 Milvus")
    parser.add_argument("--skip-vectors", action="store_true", help="只写 MySQL")
    args = parser.parse_args()

    faq_file = settings.DATA_DIR.parent / "faq" / "faq_seed.json"
    if not faq_file.exists():
        logger.error("FAQ 种子文件不存在：%s（先运行 python scripts/build_faq.py）", faq_file)
        return

    items = json.loads(faq_file.read_text(encoding="utf-8"))
    faq = MySQLFAQ()
    faq.ensure_schema()
    count = faq.seed_faq(items)
    logger.info("FAQ 写入 MySQL：%s 条，当前库内 %s 条", count, len(faq._questions))

    if args.skip_vectors:
        return
    from app.retrieval.vector_store import LegalVectorStore

    store = LegalVectorStore()
    # FAQ 全集很小（几十条），直接重建，避免重复累积
    store.client.drop_collection(settings.COLLECTIONS["faq"])
    store._ensure_collection("faq", settings.COLLECTIONS["faq"])
    written = store.add_faq(items)
    logger.info("FAQ 写入向量库：%s 条，总行数 %s", written, store.stats())


if __name__ == "__main__":
    main()
