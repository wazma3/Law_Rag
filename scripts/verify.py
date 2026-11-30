"""端到端自检：导入 → 配置 → 基础设施 → 模型（可选）。"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def step(name: str, fn, critical: bool = True) -> bool:
    try:
        detail = fn()
        print(f"[ OK ] {name}: {detail}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        if critical:
            traceback.print_exc()
        return False


def check_imports():
    import app.core.config  # noqa: F401
    import app.core.logging  # noqa: F401
    import app.ingest.loaders  # noqa: F401
    import app.ingest.splitter  # noqa: F401
    import app.retrieval.vector_store  # noqa: F401
    import app.retrieval.router  # noqa: F401
    import app.llm.provider  # noqa: F401
    import app.llm.prompts  # noqa: F401
    import app.services.cache  # noqa: F401
    import app.services.qa_service  # noqa: F401
    import app.api.routes  # noqa: F401
    return "11 modules"


def check_config():
    from app.core.config import settings

    return f"llm={settings.LLM_MODEL} device={settings.DEVICE} cols={list(settings.COLLECTIONS.values())}"


def check_torch():
    import torch

    return f"torch {torch.__version__} cuda={torch.cuda.is_available()} ({torch.version.cuda})"


def check_mysql():
    import pymysql
    from app.core.config import settings

    conn = pymysql.connect(
        host=settings.MYSQL_HOST, port=settings.MYSQL_PORT,
        user=settings.MYSQL_USER, password=settings.MYSQL_PASSWORD,
        database=settings.MYSQL_DB, connect_timeout=5,
    )
    with conn.cursor() as cur:
        cur.execute("SELECT VERSION()")
        version = cur.fetchone()[0]
    conn.close()
    return f"MySQL {version}"


def check_redis():
    from app.services.cache import RedisCache

    cache = RedisCache()
    return "PONG" if cache.ping() else "no pong"


def check_milvus():
    from pymilvus import MilvusClient
    from app.core.config import settings

    client = MilvusClient(
        uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}",
        db_name=settings.MILVUS_DB,
    )
    return f"databases={len(client.list_databases())} collections={client.list_collections()}"


def check_llm():
    from app.llm.provider import get_llm

    reply = get_llm().invoke("只回复两个字：收到").content.strip()
    return repr(reply[:20])


def check_embedding():
    from app.retrieval.vector_store import get_embedder

    vec = get_embedder()(["劳动合同法第三十八条"])["dense"][0]
    return f"dense_dim={len(vec)}"


STEPS = {
    "imports": check_imports,
    "config": check_config,
    "torch": check_torch,
    "mysql": check_mysql,
    "redis": check_redis,
    "milvus": check_milvus,
    "llm": check_llm,
    "embedding": check_embedding,
}


if __name__ == "__main__":
    names = sys.argv[1:] or list(STEPS)
    results = [step(n, STEPS[n]) for n in names if n in STEPS]
    print(f"\n{sum(results)}/{len(results)} 通过")
    sys.exit(0 if all(results) else 1)
