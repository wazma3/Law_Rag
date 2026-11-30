"""FAQ 精确通道的三道闸门：softmax + BM25 绝对分 + 关键词覆盖率。"""
from rank_bm25 import BM25Okapi

from app.services.cache import MySQLFAQ, tokenize

QUESTIONS = [
    "公司不交社保员工能主张什么权利",
    "试用期被辞退有没有补偿",
    "民间借贷利率超过多少算高利贷",
    "离婚时婚前买的房子怎么分割",
    "交通事故责任认定不服怎么办",
]
ANSWERS = [f"答案{i}" for i in range(len(QUESTIONS))]


def make_faq() -> MySQLFAQ:
    faq = MySQLFAQ()  # 构造不连数据库
    faq._questions = QUESTIONS
    faq._answers = ANSWERS
    faq._q_tokens = [set(tokenize(q)) for q in QUESTIONS]
    faq._bm25 = BM25Okapi([tokenize(q) for q in QUESTIONS])
    return faq


def test_exact_question_hits():
    answer, confidence = make_faq().search(QUESTIONS[0])

    assert answer == ANSWERS[0]
    assert confidence >= 0.85


def test_unrelated_question_is_rejected():
    answer, _ = make_faq().search("今天天气怎么样")

    assert answer is None


def test_single_common_word_is_rejected_by_absolute_score():
    # 关键词覆盖率可能很高，但 BM25 原始分不够，不能命中
    answer, _ = make_faq().search("员工")

    assert answer is None


def test_empty_index_returns_none():
    faq = MySQLFAQ()

    assert faq.search("任何问题") == (None, 0.0)
