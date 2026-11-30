"""三级缓存：Redis（热）-> MySQL（FAQ 全量 + BM25）-> 语义缓存。

对应文档中的「Redis→MySQL→BM25 三级缓存」，命中率目标 35%+。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading

import jieba
import pymysql
import redis
from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.core.logging import logger


def tokenize(text: str) -> list[str]:
    return [t for t in jieba.lcut(text.lower().strip()) if t.strip()]


def _key(prefix: str, text: str) -> str:
    return f"{prefix}:{hashlib.md5(text.strip().encode()).hexdigest()}"


class RedisCache:
    def __init__(self) -> None:
        self.client = redis.Redis(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            password=settings.REDIS_PASSWORD,
            db=settings.REDIS_DB,
            decode_responses=True,
            socket_timeout=2,
        )

    def get(self, role: str, question: str) -> dict | None:
        try:
            raw = self.client.get(_key(f"lm:answer:{role}", question))
            return json.loads(raw) if raw else None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis 读取失败: %s", exc)
            return None

    def set(self, role: str, question: str, payload: dict, ttl: int | None = None) -> None:
        try:
            self.client.setex(
                _key(f"lm:answer:{role}", question),
                ttl or settings.REDIS_TTL,
                json.dumps(payload, ensure_ascii=False),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis 写入失败: %s", exc)

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:  # noqa: BLE001
            return False


class MySQLFAQ:
    """FAQ 精确问答：BM25 + 双闸门（绝对分数 + 词覆盖率）。

    只靠 softmax 是危险的：softmax 是相对分布，只要有一条 FAQ 比其他条稍微
    多命中一个词，它的概率就会接近 1.0 —— 哪怕这条 FAQ 和问题基本无关。
    所以在 softmax 之外叠加两道绝对校验。
    """

    def __init__(self) -> None:
        self._questions: list[str] = []
        self._answers: list[str] = []
        self._q_tokens: list[set[str]] = []
        self._bm25: BM25Okapi | None = None
        self._lock = threading.Lock()

    def _conn(self):
        return pymysql.connect(
            host=settings.MYSQL_HOST,
            port=settings.MYSQL_PORT,
            user=settings.MYSQL_USER,
            password=settings.MYSQL_PASSWORD,
            database=settings.MYSQL_DB,
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
            autocommit=True,
        )

    def ensure_schema(self) -> None:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {settings.MYSQL_TABLE} (
                    id BIGINT PRIMARY KEY AUTO_INCREMENT,
                    question VARCHAR(512) NOT NULL,
                    answer TEXT NOT NULL,
                    category VARCHAR(64) DEFAULT '通用',
                    source VARCHAR(64) DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE KEY uk_question (question(191))
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id BIGINT PRIMARY KEY AUTO_INCREMENT,
                    session_id VARCHAR(64) NOT NULL,
                    role ENUM('user','assistant') NOT NULL,
                    content MEDIUMTEXT NOT NULL,
                    intent VARCHAR(32) DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    INDEX idx_session (session_id, id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )
        logger.info("MySQL 表已就绪：%s / conversations", settings.MYSQL_TABLE)

    def reload(self) -> None:
        with self._lock:
            with self._conn() as conn, conn.cursor() as cur:
                cur.execute(
                    f"SELECT question, answer FROM {settings.MYSQL_TABLE} "
                    "ORDER BY id DESC LIMIT %s",
                    (settings.FAQ_TOP_N,),
                )
                rows = cur.fetchall()
            self._questions = [r["question"] for r in rows]
            self._answers = [r["answer"] for r in rows]
            self._q_tokens = [set(tokenize(q)) for q in self._questions]
            self._bm25 = BM25Okapi([tokenize(q) for q in self._questions]) if self._questions else None
            logger.info("FAQ 已载入 %s 条，BM25 索引就绪", len(self._questions))

    def search(self, query: str, threshold: float | None = None) -> tuple[str | None, float]:
        """返回 (标准答案, 置信度)。

        命中需同时满足：
        1. softmax 置信度 >= threshold（相对优势）
        2. BM25 原始分 >= min_score（绝对相关）
        3. 问题关键词被 FAQ 覆盖的比例 >= min_coverage
        """
        threshold = threshold if threshold is not None else settings.BM25_THRESHOLD
        if not self._bm25 or not self._questions:
            return None, 0.0

        q_tokens = tokenize(query)
        scores = self._bm25.get_scores(q_tokens)
        if len(scores) == 0 or max(scores) <= 0:
            return None, 0.0

        # 闸门 2：绝对相关度（与 FAQ 库规模无关，避免小库虚高）
        peak = max(scores)
        if peak < settings.BM25_MIN_SCORE:
            return None, 0.0

        best = int(max(range(len(scores)), key=lambda i: scores[i]))

        # 闸门 3：关键词覆盖率（过滤「只共有一两个虚词」的伪命中）
        query_terms = {t for t in q_tokens if len(t) >= 2}  # 去掉单字，法律问题里单字噪声大
        if query_terms:
            covered = query_terms & self._q_tokens[best]
            coverage = len(covered) / len(query_terms)
            if coverage < settings.BM25_MIN_COVERAGE:
                return None, 0.0
        else:
            return None, 0.0

        # 闸门 1：softmax 相对置信度
        exps = [math.exp((s - peak) * 8) for s in scores]
        total = sum(exps) or 1.0
        confidence = exps[best] / total

        if confidence >= threshold:
            return self._answers[best], confidence
        return None, confidence

    # ---------------------------------------------------------- 会话历史
    def append_message(self, session_id: str, role: str, content: str, intent: str = "") -> None:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO conversations (session_id, role, content, intent) VALUES (%s,%s,%s,%s)",
                (session_id, role, content[:60000], intent[:32]),
            )

    def get_history(self, session_id: str, limit: int = 5) -> list[dict]:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT role, content FROM conversations WHERE session_id=%s "
                "ORDER BY id DESC LIMIT %s",
                (session_id, limit * 2),
            )
            rows = cur.fetchall()[::-1]
        history, pending_q = [], None
        for row in rows:
            if row["role"] == "user":
                pending_q = row["content"]
            elif pending_q is not None:
                history.append({"question": pending_q, "answer": row["content"]})
                pending_q = None
        return history[-limit:]

    def clear_history(self, session_id: str) -> None:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM conversations WHERE session_id=%s", (session_id,))

    def seed_faq(self, items: list[dict]) -> int:
        with self._conn() as conn, conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {settings.MYSQL_TABLE} (question, answer, category, source) "
                "VALUES (%s,%s,%s,%s) "
                # 种子文件是 FAQ 的唯一事实源：重复执行时同步答案/分类/依据
                "ON DUPLICATE KEY UPDATE answer=VALUES(answer), "
                "category=VALUES(category), source=VALUES(source)",
                [(i["question"], i["answer"], i.get("category", "通用"), i.get("source", "")) for i in items],
            )
        self.reload()
        return len(items)


GREETING_PATTERNS = [
    (re.compile(r"^(你好|您好|hi|hello|嗨)[!！。.\s]*$", re.I), "您好，我是律智 LegalMind。可以问我法条、类案、合同条款或办事流程。"),
    (re.compile(r"^(你是谁|你叫什么|介绍一下你自己)[?？]?$"), "我是律智 LegalMind，一个基于 RAG 的法律问答助手。回答只引用可溯源的法条与判例。"),
    (re.compile(r"^(在吗|在不在|有人吗)[?？]?$"), "我在。请直接描述您的法律问题，越具体越好。"),
]


def match_greeting(text: str) -> str | None:
    cleaned = text.strip()
    for pattern, reply in GREETING_PATTERNS:
        if pattern.match(cleaned):
            return reply
    return None
