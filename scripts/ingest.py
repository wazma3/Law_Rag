"""离线入库：加载 -> 分块 -> 向量化 -> 写 Milvus；FAQ -> MySQL。

用法：
    python -m scripts.ingest                # 处理 data/raw 下全部目录
    python -m scripts.ingest --domain law   # 只处理某一业务域
    python -m scripts.ingest --reset        # 先清空对应 Collection
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings
from app.core.logging import logger
from app.ingest.loaders import load_directory
from app.ingest.splitter import chunk_documents
from app.retrieval.vector_store import LegalVectorStore
from app.services.semantic_cache import SemanticCache

DOMAIN_DIRS = {
    "law": "law_data",
    "case": "case_data",
    "contract": "contract_data",
}


def ingest_domain(store: LegalVectorStore, domain: str, reset: bool = False) -> int:
    directory = settings.DATA_DIR / DOMAIN_DIRS[domain]
    if not directory.exists():
        logger.warning("目录不存在，跳过：%s", directory)
        return 0

    if reset:
        store.client.drop_collection(settings.COLLECTIONS[domain])
        store._ensure_collection(domain, settings.COLLECTIONS[domain])
        logger.info("已重置 Collection %s", settings.COLLECTIONS[domain])

    docs = load_directory(directory)
    if not docs:
        logger.warning("%s 目录下没有可加载文档", directory)
        return 0
    level = settings.ACCESS_BY_SOURCE.get(domain, "public")
    logger.info(
        "%s：%s 个原始文档，目录默认密级 access_level=%s（可被 _access.json 按文件覆盖）",
        domain, len(docs), level,
    )

    chunks = chunk_documents(docs)
    logger.info("%s：%s 个原始文档 -> %s 个子块", domain, len(docs), len(chunks))
    return store.add_documents(domain, chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="LegalMind 离线入库")
    parser.add_argument("--domain", choices=list(DOMAIN_DIRS), help="只处理指定业务域")
    parser.add_argument("--reset", action="store_true", help="写入前清空 Collection")
    args = parser.parse_args()

    store = LegalVectorStore()
    domains = [args.domain] if args.domain else list(DOMAIN_DIRS)
    total = 0
    for domain in domains:
        total += ingest_domain(store, domain, args.reset)

    logger.info("入库完成，共写入 %s 条", total)
    logger.info("各 Collection 行数：%s", store.stats())
    SemanticCache().clear()  # 旧答案的引用已过期，清 L3（L1 精确缓存仍建议手工清 lm:answer:*）


if __name__ == "__main__":
    main()
