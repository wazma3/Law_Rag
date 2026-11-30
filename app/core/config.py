"""统一配置：config.ini -> 进程内单例 Config。

敏感项优先级：环境变量 > config.ini。
"""
from __future__ import annotations

import configparser
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent  # app/core/config.py -> 项目根
CONFIG_FILE = ROOT / "config.ini"


def _abs(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (ROOT / p)


class Settings:
    def __init__(self, config_file: Path | None = None) -> None:
        cfg = configparser.ConfigParser()
        cfg.read(config_file or CONFIG_FILE, encoding="utf-8")
        self._cfg = cfg

        # ---- 路径 ----
        self.ROOT = ROOT
        self.LOG_DIR = _abs(cfg.get("log", "log_dir", fallback="logs"))
        self.LOG_CONSOLE_LEVEL = cfg.getint("log", "log_console_level", fallback=20)
        self.LOG_FILE_LEVEL = cfg.getint("log", "log_file_level", fallback=20)
        self.DATA_DIR = _abs(cfg.get("data", "data_dir", fallback="data/raw"))

        # ---- MySQL ----
        self.MYSQL_HOST = cfg.get("mysql", "host", fallback="127.0.0.1")
        self.MYSQL_PORT = cfg.getint("mysql", "port", fallback=3306)
        self.MYSQL_USER = cfg.get("mysql", "user", fallback="root")
        self.MYSQL_PASSWORD = os.getenv("LEGALMIND_MYSQL_PASSWORD") or cfg.get(
            "mysql", "password", fallback=""
        )
        self.MYSQL_DB = cfg.get("mysql", "database", fallback="legalmind")
        self.MYSQL_TABLE = cfg.get("mysql", "table", fallback="legal_faq")

        # ---- Redis ----
        self.REDIS_HOST = cfg.get("redis", "host", fallback="127.0.0.1")
        self.REDIS_PORT = cfg.getint("redis", "port", fallback=6379)
        self.REDIS_PASSWORD = os.getenv("LEGALMIND_REDIS_PASSWORD") or cfg.get(
            "redis", "password", fallback=""
        )
        self.REDIS_DB = cfg.getint("redis", "db", fallback=0)
        self.REDIS_TTL = cfg.getint("redis", "ttl", fallback=3600)
        self.FAQ_TOP_N = cfg.getint("redis", "faq_top_n", fallback=2000)

        # ---- Milvus ----
        self.MILVUS_HOST = cfg.get("milvus", "host", fallback="127.0.0.1")
        self.MILVUS_PORT = cfg.getint("milvus", "port", fallback=19530)
        self.MILVUS_DB = cfg.get("milvus", "database_name", fallback="legalmind")
        self.COLLECTIONS = {
            "law": cfg.get("milvus", "col_law", fallback="legal_law"),
            "case": cfg.get("milvus", "col_case", fallback="legal_case"),
            "contract": cfg.get("milvus", "col_contract", fallback="legal_contract"),
            "faq": cfg.get("milvus", "col_faq", fallback="legal_faq"),
        }

        # ---- LLM ----
        self.LLM_MODEL = os.getenv("LEGALMIND_LLM_MODEL") or cfg.get(
            "model", "llm_model", fallback="deepseek-chat"
        )
        self.LLM_API_KEY = os.getenv("LEGALMIND_LLM_API_KEY") or cfg.get(
            "model", "llm_api_key", fallback=""
        )
        self.LLM_BASE_URL = os.getenv("LEGALMIND_LLM_BASE_URL") or cfg.get(
            "model", "llm_base_url", fallback="https://api.deepseek.com/v1"
        )

        # ---- 本地模型 ----
        self.EMBEDDING_MODEL_PATH = str(_abs(cfg.get("model", "embedding_path", fallback="models/bge-m3")))
        self.RERANK_MODEL_PATH = str(_abs(cfg.get("model", "rerank_path", fallback="models/bge-reranker-large")))
        self.BERT_BASE_PATH = str(_abs(cfg.get("model", "bert_base_path", fallback="models/bert-base-chinese")))
        self.BERT_INTENT_PATH = str(_abs(cfg.get("model", "bert_intent_path", fallback="models/bert-intent-classifier")))
        self.BERT_TRAIN_DATA = str(_abs(cfg.get("model", "bert_train_data", fallback="data/intent/train.jsonl")))

        # ---- 检索 ----
        self.PARENT_CHUNK_SIZE = cfg.getint("retrieval", "parent_chunk_size", fallback=1200)
        self.CHILD_CHUNK_SIZE = cfg.getint("retrieval", "child_chunk_size", fallback=300)
        self.CHUNK_OVERLAP = cfg.getint("retrieval", "chunk_overlap", fallback=50)
        self.RETRIEVAL_K = cfg.getint("retrieval", "retrieval_k", fallback=10)
        self.CANDIDATE_M = cfg.getint("retrieval", "candidate_m", fallback=4)
        self.DENSE_WEIGHT = cfg.getfloat("retrieval", "dense_weight", fallback=1.0)
        self.SPARSE_WEIGHT = cfg.getfloat("retrieval", "sparse_weight", fallback=0.7)
        self.FILTER_REPEALED = cfg.getboolean("retrieval", "filter_repealed", fallback=True)

        # ---- 缓存 ----
        self.BM25_THRESHOLD = cfg.getfloat("cache", "bm25_threshold", fallback=0.85)
        self.BM25_MIN_SCORE = cfg.getfloat("cache", "bm25_min_score", fallback=6.0)
        self.BM25_MIN_COVERAGE = cfg.getfloat("cache", "bm25_min_coverage", fallback=0.45)
        self.SEMANTIC_THRESHOLD = cfg.getfloat("cache", "semantic_threshold", fallback=0.93)

        # ---- 应用 ----
        self.VALID_DOMAINS = eval(cfg.get("app", "valid_domains", fallback='["law","case","contract","faq"]'))
        self.SERVICE_HOTLINE = cfg.get("app", "service_hotline", fallback="400-800-1234")
        self.MAX_CONCURRENT_LLM = cfg.getint("app", "max_concurrent_llm", fallback=8)
        self.MAX_CITATIONS = cfg.getint("app", "max_citations", fallback=8)

        # ---- 行级权限 ----
        # 角色等级：数字越大可见范围越广（见 app/core/access.py）
        self.ACCESS_ROLES = {
            "public": 0,
            "intern": 1,
            "partner": 2,
        }
        # 各业务域入库时的默认密级（按来源目录赋值）
        self.ACCESS_BY_SOURCE = {
            domain: cfg.get("access", domain, fallback="public")
            for domain in self.COLLECTIONS
        }

        # ---- 设备 ----
        self.DEVICE = os.getenv("LEGALMIND_DEVICE") or cfg.get("device", "device", fallback="cpu")

        # 日志目录先建好
        self.LOG_DIR.mkdir(parents=True, exist_ok=True)

    @property
    def use_fp16(self) -> bool:
        return self.DEVICE == "cuda"


settings = Settings()
