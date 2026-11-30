"""语义缓存：阈值命中、角色隔离、法律安全阀（否定/数量/法条编号）。"""
from __future__ import annotations

import fnmatch
import json

from app.services.semantic_cache import SemanticCache

Q1 = "试用期被辞退有补偿吗"
Q1_PARAPHRASE = "试用期辞退有补偿吗"
Q1_NEGATED = "试用期被辞退没有补偿吗"
Q1_ANOT_A = "试用期被辞退有没有补偿"
Q_OTHER = "公司不交社保怎么办"

Q_YEAR3 = "工作3年有几天年假"
Q_YEAR5 = "工作5年有几天年假"
Q_YEAR3_CN = "工作三年有几天年假"

Q_REFUND = "定金能退吗"
Q_REFUND_HOWMUCH = "定金能退多少"

Q_ARTICLE = "民法典第五百七十七条是什么"

Q_DIFF = "定金和订金有什么区别"
Q_DIFF_SYNONYM = "定金与订金有什么不同"      # 「不同」不是否定，不应误伤

Q_CAN_CANCEL = "公司不交社保员工可以解除合同吗"
Q_CANNOT_CANCEL = "公司不交社保员工不可以解除合同吗"   # 两边都含「不」，比较的是个数

Q_BEFORE_MARRIAGE = "离婚时婚前买的房子怎么分割"
Q_AFTER_MARRIAGE = "离婚时婚后买的房子怎么分割"

VEC_A = [1.0, 0.0, 0.0]
VEC_A_SIM = [0.99, 0.05, 0.0]   # 与 VEC_A 余弦 ≈ 0.9987
VEC_B = [0.0, 1.0, 0.0]

DEFAULT_VECTORS = {
    Q1: VEC_A,
    Q1_PARAPHRASE: VEC_A_SIM,
    Q1_NEGATED: VEC_A,          # 故意同向量：安全阀必须独立拦下
    Q1_ANOT_A: VEC_A,
    Q_OTHER: VEC_B,
    Q_YEAR3: VEC_A,
    Q_YEAR5: VEC_A,
    Q_YEAR3_CN: VEC_A,
    Q_REFUND: VEC_A,
    Q_REFUND_HOWMUCH: VEC_A,
    Q_DIFF: VEC_A,
    Q_DIFF_SYNONYM: VEC_A,
    Q_CAN_CANCEL: VEC_A,
    Q_CANNOT_CANCEL: VEC_A,
    Q_BEFORE_MARRIAGE: VEC_A,
    Q_AFTER_MARRIAGE: VEC_A,
}

PAYLOAD = {"answer": "缓存答案", "intent": "法条查询", "strategy": "direct", "citations": []}


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[str] = []

    def __call__(self, texts):
        self.calls.extend(texts)
        return {"dense": [self.vectors[t] for t in texts]}


class FakeRedis:
    """只实现语义缓存用到的 Hash / TTL / scan 操作。"""

    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}
        self.expires: dict[str, int] = {}

    def hset(self, key, field, value):
        self.hashes.setdefault(key, {})[field] = value
        return 1

    def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    def expire(self, key, ttl):
        self.expires[key] = ttl
        return True

    def delete(self, *keys):
        removed = 0
        for key in keys:
            removed += int(key in self.hashes)
            self.hashes.pop(key, None)
        return removed

    def scan_iter(self, pattern):
        for key in list(self.hashes):
            if fnmatch.fnmatch(key, pattern):
                yield key

    def hlen(self, key):
        return len(self.hashes.get(key, {}))


def make_cache(threshold: float = 0.93, ttl: int = 3600, refresh_seconds: float = 0.0):
    embedder = FakeEmbedder(dict(DEFAULT_VECTORS))
    client = FakeRedis()
    cache = SemanticCache(
        client=client, embedder=embedder, threshold=threshold, ttl=ttl,
        refresh_seconds=refresh_seconds,
    )
    return cache, client, embedder


def test_paraphrase_above_threshold_hits():
    cache, _, _ = make_cache()
    cache.set("public", Q1, PAYLOAD)

    assert cache.get("public", Q1_PARAPHRASE) == PAYLOAD


def test_unrelated_question_misses():
    cache, _, _ = make_cache()
    cache.set("public", Q1, PAYLOAD)

    assert cache.get("public", Q_OTHER) is None


def test_entries_are_isolated_by_role():
    cache, _, _ = make_cache()
    cache.set("partner", Q1, PAYLOAD)

    assert cache.get("public", Q1_PARAPHRASE) is None
    assert cache.get("partner", Q1_PARAPHRASE) == PAYLOAD


def test_negation_mismatch_is_rejected_even_with_same_vector():
    cache, _, _ = make_cache()
    cache.set("public", Q1, PAYLOAD)

    assert cache.get("public", Q1_NEGATED) is None


def test_anot_a_question_is_not_treated_as_negation():
    # 「有没有补偿」是正反问，不是否定；不应误伤同义改写
    cache, _, _ = make_cache()
    cache.set("public", Q1_ANOT_A, PAYLOAD)

    assert cache.get("public", Q1) == PAYLOAD


def test_quantity_mismatch_is_rejected_even_with_same_vector():
    cache, _, _ = make_cache()
    cache.set("public", Q_YEAR3, PAYLOAD)

    assert cache.get("public", Q_YEAR5) is None


def test_chinese_and_arabic_numerals_are_equivalent():
    cache, _, _ = make_cache()
    cache.set("public", Q_YEAR3_CN, PAYLOAD)

    assert cache.get("public", Q_YEAR3) == PAYLOAD


def test_amount_question_mismatch_is_rejected():
    cache, _, _ = make_cache()
    cache.set("public", Q_REFUND, PAYLOAD)

    assert cache.get("public", Q_REFUND_HOWMUCH) is None


def test_different_word_is_not_treated_as_negation():
    # 「有什么区别」vs「有什么不同」是同义改写，「不同」里的「不」不算否定
    cache, _, _ = make_cache()
    cache.set("public", Q_DIFF, PAYLOAD)

    assert cache.get("public", Q_DIFF_SYNONYM) == PAYLOAD


def test_modal_negation_is_detected_even_when_both_contain_negation_chars():
    # 两句都含「不交」，只看「有没有否定词」会漏判；要比较否定标记个数
    cache, _, _ = make_cache()
    cache.set("public", Q_CAN_CANCEL, PAYLOAD)

    assert cache.get("public", Q_CANNOT_CANCEL) is None


def test_antonym_pair_is_rejected_even_with_high_similarity():
    # 婚前 vs 婚后：相似度 0.9754，安全阀必须靠反义词表拦下
    cache, _, _ = make_cache()
    cache.set("public", Q_BEFORE_MARRIAGE, PAYLOAD)

    assert cache.get("public", Q_AFTER_MARRIAGE) is None


def test_article_questions_bypass_cache_without_embedding():
    cache, client, embedder = make_cache()

    cache.set("public", Q_ARTICLE, PAYLOAD)
    assert cache.get("public", Q_ARTICLE) is None

    assert embedder.calls == []
    assert client.hashes == {}


def test_ttl_is_applied_on_write():
    cache, client, _ = make_cache(ttl=1234)
    cache.set("public", Q1, PAYLOAD)

    assert client.expires["lm:sem:public"] == 1234


def test_threshold_zero_disables_cache():
    cache, client, embedder = make_cache(threshold=0)
    cache.set("public", Q1, PAYLOAD)

    assert cache.get("public", Q1_PARAPHRASE) is None
    assert embedder.calls == []
    assert client.hashes == {}


def test_corrupt_entry_is_skipped_and_valid_entry_still_hits():
    cache, client, _ = make_cache()
    client.hashes["lm:sem:public"] = {"bad": "{not json"}

    assert cache.get("public", Q1_PARAPHRASE) is None

    cache.set("public", Q1, PAYLOAD)
    assert cache.get("public", Q1_PARAPHRASE) == PAYLOAD


def test_payload_without_answer_is_ignored():
    cache, client, _ = make_cache()
    client.hashes["lm:sem:public"] = {
        "x": json.dumps({"question": Q1, "payload": {"intent": "x"},
                         "vector": "AAAA", "ts": 1.0})
    }

    assert cache.get("public", Q1_PARAPHRASE) is None


def test_clear_removes_index_and_redis_entries():
    cache, client, _ = make_cache()
    cache.set("public", Q1, PAYLOAD)
    assert cache.count("public") == 1

    assert cache.clear() == 1
    assert cache.count("public") == 0
    assert cache.get("public", Q1_PARAPHRASE) is None
