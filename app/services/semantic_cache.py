"""语义缓存（L3）：问题向量相似度 ≥ 阈值时复用已生成的答案。

缓存层级：Redis 精确缓存 -> MySQL FAQ/BM25 -> 本模块 -> RAG + LLM。

设计要点
- 存储：Redis Hash，按角色隔离（`lm:sem:{role}`），field = 问题 md5；
  value 存问题、答案 payload、float32 向量（base64）与写入时间；
- 检索：进程内 numpy 矩阵做余弦相似度（条目上限 2000，单次 O(N)）；
- 安全阀（法律场景）：以下情况不查也不写——
  1. 问题含法条编号（「第X条/款/项」），编号不同结论可能完全不同；
  2. 否定词出现与否不一致（「有补偿吗」vs「没有补偿吗」）；
  3. 数量词不一致（「工作3年」vs「工作5年」，「能退吗」vs「能退多少」）；
- 失效：Redis key 与精确缓存共用 TTL；重跑入库后调用 clear()；
- 降级：Redis / embedding 任何异常都只记日志并返回未命中，不影响主链路；
- 多进程：每个进程有 30s 的本地索引刷新窗口，多 worker 下新条目最多延迟 30s 可见。
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass

import numpy as np
import redis

from app.core.config import settings
from app.core.logging import logger

_KEY_PREFIX = "lm:sem"
_MAX_ENTRIES = 2000
_REFRESH_SECONDS = 30.0

# 法条编号：第五百七十七条 / 第577条 / 第三款
_ARTICLE_RE = re.compile(r"第[零〇一二三四五六七八九十百千万亿两\d]+(?:条|款|项)")
# 正反问（有没有/能不能/可不可以）不是否定，先去掉再判断
_ANOT_A_RE = re.compile(r"有没有|能不能|可不可以|要不要|是不是|会不会|该不该|需不需要|有无")
# 含否定字但本身不是否定的词：「有什么区别」vs「有什么不同」是同义改写，
# 不能因为「不同」里有「不」就判成否定翻转
_NON_NEGATION_RE = re.compile(r"不同|不一样|不一致|不仅|不但|不过|不少|不断|无疑|未必不")
# 否定标记。比较的是**个数**而不是「有没有」：
# 「可以解除」vs「不可以解除」两边都含「不交」，只看有无会漏判
_NEGATION_RE = re.compile(r"没有|没|无|未|非|不|禁止|拒绝|免除|免于")
# 「多少/多久/多高」这类数量疑问句与「能不能退」不是同一个问题；
# 具体用哪个疑问词不重要，统一归一为一个 token
_AMOUNT_RE = re.compile(r"多少|多久|几年|几个月|几天|多大|多远|多长|多高|多低")
_AMOUNT_TOKEN = "amount:?"
# 法律场景最容易被「差一个字、结论相反」坑掉的词对（演示级，可扩展为词表文件）
_ANTONYM_PAIRS = [
    ("婚前", "婚后"),
    ("主动辞职", "辞退"),
    ("主动辞职", "开除"),
    ("社保", "公积金"),
    ("合法", "违法"),
    ("有效", "无效"),
    ("定金", "订金"),
]
# 阿拉伯数字 + 可选单位
_NUM_UNIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(个月|年|月|日|天|元|万|岁|次|倍|级|%|％)?")
# 中文数字 + 单位（必须带单位，避免把「一方」「二次」里的数字当成数量）
_CN_NUM_UNIT_RE = re.compile(
    r"([零〇一二三四五六七八九十百千万亿两]+)\s*(个月|年|月|日|天|元|万|岁|次|倍|级|%)"
)

_CN_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000}


def _cn_to_int(text: str) -> float:
    """把常见中文数字转成整数：十五 -> 15，三千五百 -> 3500。"""
    total = 0
    section = 0
    number = 0
    for ch in text:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
        elif ch in ("十", "百", "千"):
            section += (number or 1) * _CN_UNITS[ch]
            number = 0
        elif ch == "万":
            section = (section + number) * _CN_UNITS[ch]
            total += section
            section = number = 0
        elif ch == "亿":
            total = (total + section + number) * _CN_UNITS[ch]
            section = number = 0
    return float(total + section + number)


def _cacheable(text: str) -> bool:
    """含法条编号的问题不做语义缓存（阈值再高也可能答错）。"""
    return not _ARTICLE_RE.search(text)


def _negation_count(text: str) -> int:
    """否定标记个数。先剔除「不同/不仅」这类伪否定，再统一正反问写法。"""
    cleaned = _ANOT_A_RE.sub("", text)
    cleaned = _NON_NEGATION_RE.sub("", cleaned)
    cleaned = cleaned.replace("没有", "没")
    return len(_NEGATION_RE.findall(cleaned))


def _antonym_conflict(a: str, b: str) -> bool:
    """反义/互斥词对：一方提 X、另一方提 Y（且未提 X）视为不同问题。"""
    for x, y in _ANTONYM_PAIRS:
        if ((x in a and y in b and y not in a) or (y in a and x in b and x not in a)):
            return True
    return False


def _quantity_tokens(text: str) -> set[str]:
    """抽取可比较的数量信息：数字+单位，以及统一后的数量疑问词。"""
    tokens: set[str] = set()
    for m in _NUM_UNIT_RE.finditer(text):
        unit = (m.group(2) or "").replace("％", "%")
        tokens.add(f"{float(m.group(1)):g}{unit}")
    for m in _CN_NUM_UNIT_RE.finditer(text):
        tokens.add(f"{_cn_to_int(m.group(1)):g}{m.group(2)}")
    for _ in _AMOUNT_RE.finditer(text):
        tokens.add(_AMOUNT_TOKEN)
    return tokens


def _consistent(query: str, cached_question: str) -> bool:
    # 否定个数不同（含「可以」vs「不可以」）就不是同一个问题
    if _negation_count(query) != _negation_count(cached_question):
        return False
    if _antonym_conflict(query, cached_question):
        return False
    return _quantity_tokens(query) == _quantity_tokens(cached_question)


# 离线评估脚本用：与线上判断保持同一套逻辑
def is_cacheable(question: str) -> bool:
    return _cacheable(question)


def is_consistent(query: str, cached_question: str) -> bool:
    return _consistent(query, cached_question)


def _normalize(vec) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm else arr


def _encode(vec: np.ndarray) -> str:
    return base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode("ascii")


def _decode(blob: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(blob), dtype=np.float32)


@dataclass
class _Entry:
    question: str
    payload: dict
    vector: np.ndarray
    ts: float


class SemanticCache:
    """L3 语义缓存。threshold <= 0 表示关闭（config.ini 的 `semantic_threshold = 0`）。"""

    def __init__(
        self,
        client: redis.Redis | None = None,
        embedder=None,
        threshold: float | None = None,
        ttl: int | None = None,
        max_entries: int = _MAX_ENTRIES,
        refresh_seconds: float = _REFRESH_SECONDS,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self.threshold = settings.SEMANTIC_THRESHOLD if threshold is None else threshold
        self.ttl = settings.REDIS_TTL if ttl is None else ttl
        self.max_entries = max(1, max_entries)
        self.refresh_seconds = refresh_seconds
        self._entries: dict[str, list[_Entry]] = {}
        self._loaded_at: dict[str, float] = {}
        self._lock = threading.RLock()

    @property
    def enabled(self) -> bool:
        return self.threshold > 0

    @property
    def client(self) -> redis.Redis:
        if self._client is None:
            self._client = redis.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                password=settings.REDIS_PASSWORD,
                db=settings.REDIS_DB,
                decode_responses=True,
                socket_timeout=2,
            )
        return self._client

    # ------------------------------------------------------------ 对外
    def get(self, role: str, question: str) -> dict | None:
        """命中返回与精确缓存相同结构的 payload，否则 None。"""
        if not self.enabled or not _cacheable(question):
            return None
        try:
            with self._lock:
                entries = self._load(role)
            if not entries:
                return None
            qvec = self._embed_query(question)
            sims = np.stack([e.vector for e in entries]) @ qvec
            best = int(np.argmax(sims))
            score = float(sims[best])
            if score < self.threshold:
                logger.debug("语义缓存未达阈值（%.4f）：%s", score, question)
                return None
            entry = entries[best]
            if not _consistent(question, entry.question):
                logger.info("语义缓存相似但安全阀拒绝（%.4f）：%s", score, entry.question)
                return None
            logger.info("语义缓存命中（%.4f）：%s", score, entry.question)
            return entry.payload
        except Exception as exc:  # noqa: BLE001
            logger.warning("语义缓存查询失败，降级为 RAG: %s", exc)
            return None

    def set(self, role: str, question: str, payload: dict) -> None:
        """写入缓存；与 Redis 精确缓存同一个 TTL。"""
        if not self.enabled or not _cacheable(question) or not payload.get("answer"):
            return
        try:
            vec = self._embed_query(question)
            record = {
                "question": question,
                "payload": payload,
                "vector": _encode(vec),
                "ts": time.time(),
            }
            field = hashlib.md5(question.strip().encode()).hexdigest()
            key = f"{_KEY_PREFIX}:{role}"
            self.client.hset(key, field, json.dumps(record, ensure_ascii=False))
            self.client.expire(key, self.ttl)
            with self._lock:
                if role in self._entries:
                    entries = [e for e in self._entries[role] if e.question != question]
                    entries.append(_Entry(question, payload, vec, record["ts"]))
                    self._entries[role] = entries[-self.max_entries:]
                else:
                    # 未加载时不要伪造索引，下次查询从 Redis 全量加载
                    self._loaded_at.pop(role, None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("语义缓存写入失败: %s", exc)

    def clear(self, role: str | None = None) -> int:
        """清理缓存。重跑入库后必须调用，避免引用旧语料。"""
        removed = 0
        try:
            if role:
                removed = int(self.client.delete(f"{_KEY_PREFIX}:{role}") or 0)
            else:
                keys = list(self.client.scan_iter(f"{_KEY_PREFIX}:*"))
                if keys:
                    removed = int(self.client.delete(*keys) or 0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("语义缓存清理失败: %s", exc)
        with self._lock:
            if role:
                self._entries.pop(role, None)
                self._loaded_at.pop(role, None)
            else:
                self._entries.clear()
                self._loaded_at.clear()
        if removed:
            logger.info("已清理语义缓存：%s 个角色 key", removed)
        return removed

    def count(self, role: str) -> int:
        try:
            return int(self.client.hlen(f"{_KEY_PREFIX}:{role}"))
        except Exception:  # noqa: BLE001
            return 0

    # ------------------------------------------------------------ 内部
    def _load(self, role: str) -> list[_Entry]:
        now = time.time()
        if role in self._entries and now - self._loaded_at.get(role, 0) < self.refresh_seconds:
            return self._entries[role]

        raw = self.client.hgetall(f"{_KEY_PREFIX}:{role}") or {}
        entries: list[_Entry] = []
        for value in raw.values():
            try:
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                record = json.loads(value)
                payload = record["payload"]
                if not isinstance(payload, dict) or "answer" not in payload:
                    continue
                entries.append(
                    _Entry(
                        question=str(record["question"]),
                        payload=payload,
                        vector=_normalize(_decode(record["vector"])),
                        ts=float(record.get("ts", 0.0)),
                    )
                )
            except Exception:  # noqa: BLE001
                # 单条损坏不应该拖垮整层缓存
                continue
        entries.sort(key=lambda e: e.ts)
        entries = entries[-self.max_entries:]
        self._entries[role] = entries
        self._loaded_at[role] = now
        return entries

    def _embed_query(self, text: str) -> np.ndarray:
        if self._embedder is None:
            from app.retrieval.vector_store import get_embedder

            self._embedder = get_embedder()
        dense = self._embedder([text])["dense"][0]
        return _normalize(dense)
