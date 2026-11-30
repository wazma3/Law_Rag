"""Milvus 向量库：按业务域分 Collection，稠密+稀疏混合检索，父块回填 + rerank。

设计要点
- 四个 Collection（法律法规 / 裁判文书 / 合同模板 / FAQ）物理隔离；
- 每个 Collection 内用 metadata 行级过滤做权限与时效隔离；
- 稠密向量 BGE-M3（1024 维）+ 稀疏向量（BGE-M3 lexical weights）；
- 子块匹配、父块喂给 LLM。
"""
from __future__ import annotations

import hashlib
from typing import Iterable

from langchain_core.documents import Document
from pymilvus import AnnSearchRequest, DataType, MilvusClient, WeightedRanker

from app.core.config import settings
from app.core.logging import logger

_embedder = None
_reranker = None


def get_embedder():
    """BGE-M3 单例：同时产出 dense + sparse。"""
    global _embedder
    if _embedder is None:
        from milvus_model.hybrid import BGEM3EmbeddingFunction

        _embedder = BGEM3EmbeddingFunction(
            settings.EMBEDDING_MODEL_PATH,
            use_fp16=settings.use_fp16,
            device=settings.DEVICE,
        )
        logger.info("BGE-M3 已加载（device=%s, dim=%s）", settings.DEVICE, _embedder.dim["dense"])
    return _embedder


def get_reranker():
    """bge-reranker-large 单例。"""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(settings.RERANK_MODEL_PATH, device=settings.DEVICE)
        logger.info("BGE-Reranker 已加载（device=%s）", settings.DEVICE)
    return _reranker


def _sparse_to_dict(row) -> dict[int, float]:
    csr = row.tocsr() if hasattr(row, "tocsr") else row
    return {int(i): float(v) for i, v in zip(csr.indices, csr.data)}


class LegalVectorStore:
    def __init__(self) -> None:
        # 先用默认库建连，确保目标 database 存在后再切换
        bootstrap = MilvusClient(uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}")
        if settings.MILVUS_DB not in bootstrap.list_databases():
            bootstrap.create_database(settings.MILVUS_DB)
            logger.info("已创建 Milvus 数据库 %s", settings.MILVUS_DB)
        self.client = MilvusClient(
            uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}",
            db_name=settings.MILVUS_DB,
        )
        self.embedder = get_embedder()
        self.dense_dim = self.embedder.dim["dense"]
        for domain, name in settings.COLLECTIONS.items():
            self._ensure_collection(domain, name)

    # ---------------------------------------------------------------- schema
    def _ensure_collection(self, domain: str, name: str) -> None:
        if not self.client.has_collection(name):
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
            schema.add_field("text", DataType.VARCHAR, max_length=65535)
            dense_type = DataType.FLOAT16_VECTOR if settings.use_fp16 else DataType.FLOAT_VECTOR
            schema.add_field("dense_vector", dense_type, dim=self.dense_dim)
            schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
            schema.add_field("parent_id", DataType.VARCHAR, max_length=200)
            schema.add_field("parent_content", DataType.VARCHAR, max_length=65535)
            schema.add_field("source", DataType.VARCHAR, max_length=32)
            schema.add_field("doc_title", DataType.VARCHAR, max_length=512)
            schema.add_field("article_no", DataType.VARCHAR, max_length=64)
            schema.add_field("clause_no", DataType.VARCHAR, max_length=64)
            schema.add_field("case_no", DataType.VARCHAR, max_length=64)
            schema.add_field("effective_date", DataType.VARCHAR, max_length=32)
            schema.add_field("repealed", DataType.BOOL)
            schema.add_field("access_level", DataType.VARCHAR, max_length=32)
            schema.add_field("timestamp", DataType.VARCHAR, max_length=32)

            index_params = self.client.prepare_index_params()
            index_params.add_index(
                "dense_vector", index_name="dense_idx", index_type="IVF_FLAT",
                metric_type="IP", params={"nlist": 128},
            )
            index_params.add_index(
                "sparse_vector", index_name="sparse_idx", index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP", params={"drop_ratio_build": 0.2},
            )
            self.client.create_collection(name, schema=schema, index_params=index_params)
            logger.info("已创建 Collection %s（domain=%s）", name, domain)
        self.client.load_collection(name)

    # ---------------------------------------------------------------- write
    def add_documents(self, domain: str, documents: Iterable[Document]) -> int:
        docs = list(documents)
        if not docs:
            return 0
        texts = [d.page_content for d in docs]
        embeddings = self.embedder(texts)

        rows = []
        for i, doc in enumerate(docs):
            meta = doc.metadata
            rows.append(
                {
                    "id": hashlib.md5(f"{meta.get('parent_id','')}|{texts[i]}".encode()).hexdigest(),
                    "text": texts[i],
                    "dense_vector": embeddings["dense"][i],
                    "sparse_vector": _sparse_to_dict(embeddings["sparse"][i]),
                    "parent_id": str(meta.get("parent_id", ""))[:200],
                    "parent_content": str(meta.get("parent_content", ""))[:65535],
                    "source": str(meta.get("source", domain))[:32],
                    "doc_title": str(meta.get("file_name", ""))[:512],
                    "article_no": str(meta.get("article_no", ""))[:64],
                    "clause_no": str(meta.get("clause_no", ""))[:64],
                    "case_no": str(meta.get("case_no", ""))[:64],
                    "effective_date": str(meta.get("effective_date", ""))[:32],
                    "repealed": bool(meta.get("repealed", False)),
                    "access_level": str(meta.get("access_level", "public"))[:32],
                    "timestamp": str(meta.get("timestamp", ""))[:32],
                }
            )
        collection = settings.COLLECTIONS[domain]
        self.client.upsert(collection, rows)  # md5 主键 -> 自动去重 + 增量更新
        self.client.load_collection(collection)
        logger.info("写入 %s 条到 %s", len(rows), collection)
        return len(rows)

    # ---------------------------------------------------------------- read
    def hybrid_search(
        self,
        domain: str,
        query: str,
        k: int | None = None,
        access_levels: list[str] | None = None,
        filter_repealed: bool | None = None,
    ) -> list[Document]:
        """混合检索。

        access_levels 是**调用方已解析好的可见密级集合**（见 app.core.access.visible_levels），
        这里只负责拼表达式。传 None 表示不做权限过滤（仅限离线评估/调试）。
        """
        k = k or settings.RETRIEVAL_K
        collection = settings.COLLECTIONS[domain]

        exprs: list[str] = []
        if access_levels is not None:
            allowed = sorted({str(level).replace("'", "") for level in access_levels})
            if not allowed:
                return []  # fail-closed：可见密级为空 = 什么都不能看
            levels_expr = ", ".join(f"'{level}'" for level in allowed)
            exprs.append(f"access_level in [{levels_expr}]")

        q = self.embedder([query])
        dense_q = q["dense"][0]
        sparse_q = _sparse_to_dict(q["sparse"][0])

        should_filter = settings.FILTER_REPEALED if filter_repealed is None else filter_repealed
        if should_filter:
            exprs.append("repealed == false")
        expr = " and ".join(exprs) if exprs else None

        reqs = [
            AnnSearchRequest(
                data=[dense_q], anns_field="dense_vector",
                param={"metric_type": "IP", "params": {"nprobe": 16}},
                limit=k, expr=expr,
            ),
            AnnSearchRequest(
                data=[sparse_q], anns_field="sparse_vector",
                param={"metric_type": "IP", "params": {}},
                limit=k, expr=expr,
            ),
        ]
        hits = self.client.hybrid_search(
            collection_name=collection,
            reqs=reqs,
            ranker=WeightedRanker(settings.DENSE_WEIGHT, settings.SPARSE_WEIGHT),
            limit=k,
            output_fields=[
                "text", "parent_id", "parent_content", "source", "doc_title",
                "article_no", "clause_no", "case_no", "effective_date",
            ],
        )[0]

        docs = []
        for hit in hits:
            e = hit["entity"]
            docs.append(
                Document(
                    page_content=e.get("text", ""),
                    metadata={
                        "parent_id": e.get("parent_id", ""),
                        "parent_content": e.get("parent_content", ""),
                        "source": e.get("source", domain),
                        "doc_title": e.get("doc_title", ""),
                        "article_no": e.get("article_no", ""),
                        "clause_no": e.get("clause_no", ""),
                        "case_no": e.get("case_no", ""),
                        "effective_date": e.get("effective_date", ""),
                        "score": float(hit.get("distance", 0.0)),
                        "domain": domain,
                    },
                )
            )
        return docs  # 保留子块粒度，去重交给 rerank 之后做

    @staticmethod
    def _dedup_parents(docs: list[Document]) -> list[Document]:
        """子块命中后按 parent_id 去重，回填父块内容（小容器换大容器）。"""
        seen: dict[str, Document] = {}
        for doc in docs:
            pid = doc.metadata.get("parent_id") or doc.page_content[:64]
            if pid not in seen:
                doc.page_content = doc.metadata.get("parent_content") or doc.page_content
                seen[pid] = doc
        return list(seen.values())

    def rerank(self, query: str, docs: list[Document], top_m: int | None = None) -> list[Document]:
        """对子块精排，再按父块去重取 Top-M。

        顺序很重要：若先去重再重排，父块数往往小于 top_m（本项目实测只剩 2-3 个），
        重排会被直接短路跳过——reranker 等于没接。
        """
        top_m = top_m or settings.CANDIDATE_M
        if not docs:
            return []

        # 1. 先对子块做 CrossEncoder 精排（子块粒度细，reranker 区分度更高）
        if len(docs) > 1:
            scores = get_reranker().predict([[query, d.page_content] for d in docs])
            for doc, score in zip(docs, scores):
                doc.metadata["rerank_score"] = float(score)
            docs = [d for d, _ in sorted(zip(docs, scores), key=lambda x: float(x[1]), reverse=True)]

        # 2. 再按父块去重并回填父块内容，取前 top_m 个父块
        return self._dedup_parents(docs)[:top_m]

    def stats(self) -> dict[str, int]:
        """返回各 Collection 行数。upsert 后需 flush 才能被统计到。"""
        result: dict[str, int] = {}
        for domain, name in settings.COLLECTIONS.items():
            try:
                self.client.flush(name)
                result[domain] = int(self.client.get_collection_stats(name).get("row_count", 0))
            except Exception as exc:  # noqa: BLE001
                logger.warning("统计 %s 失败: %s", name, exc)
                result[domain] = 0
        return result

    # ---------------------------------------------------------------- FAQ 入库
    def add_faq(self, items: list[dict]) -> int:
        """把 FAQ 灌入 faq 集合，使「实务问答」域也能走向量检索。

        items: [{"question": ..., "answer": ..., "category": ...}]
        """
        if not items:
            return 0
        # 每条 FAQ 作为一个独立 chunk，question 参与检索，answer 作为父块内容
        docs = [
            Document(
                page_content=f"{item['question']}\n{item['answer']}",
                metadata={
                    "parent_id": f"faq#{i}",
                    "parent_content": f"问：{item['question']}\n答：{item['answer']}",
                    "source": "faq",
                    "file_name": item.get("category", "FAQ"),
                    "access_level": "public",
                    "repealed": False,
                },
            )
            for i, item in enumerate(items)
        ]
        return self.add_documents("faq", docs)
