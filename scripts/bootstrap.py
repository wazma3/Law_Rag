"""种子数据 + FAQ 一次性初始化。

用法：
    python -m scripts.bootstrap          # 生成种子文件并灌入 MySQL
    python -m scripts.bootstrap --all    # 同时做向量入库
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings
from app.core.logging import logger


def seed_files() -> None:
    from scripts.seed_data import write_seed_files

    write_seed_files()


def seed_faq() -> None:
    from app.services.cache import MySQLFAQ

    faq_file = settings.DATA_DIR.parent / "faq" / "faq_seed.json"
    if not faq_file.exists():
        logger.error("缺少 %s，先执行 seed_data", faq_file)
        return
    items = json.loads(faq_file.read_text(encoding="utf-8"))
    faq = MySQLFAQ()
    faq.ensure_schema()
    faq.seed_faq(items)
    logger.info("FAQ 完成：%s 条", len(faq._questions))


def seed_vectors() -> None:
    from scripts.ingest import ingest_domain
    from app.retrieval.vector_store import LegalVectorStore

    store = LegalVectorStore()
    total = sum(ingest_domain(store, d, reset=True) for d in ("law", "case", "contract"))

    # FAQ 也写入向量库，使「实务问答」域可参与语义检索
    faq_file = settings.DATA_DIR.parent / "faq" / "faq_seed.json"
    if faq_file.exists():
        items = json.loads(faq_file.read_text(encoding="utf-8"))
        total += store.add_faq(items)

    logger.info("向量入库完成：%s 条", total)
    logger.info("Collection 行数：%s", store.stats())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="同时执行向量入库")
    args = parser.parse_args()

    seed_files()
    seed_faq()
    if args.all:
        seed_vectors()


if __name__ == "__main__":
    main()
