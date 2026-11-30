"""语料完整性：法条全量可解析、生效日期与废止标记覆盖（真实 data/raw，不连数据库）。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.ingest.loaders import load_directory
from app.ingest.splitter import chunk_documents

LAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "law_data"


@pytest.fixture(scope="module")
def law_chunks():
    return chunk_documents(load_directory(LAW_DIR))


def test_corpus_is_not_truncated(law_chunks):
    # 2026-11-17 扩语料后约 3550 块；低于 3000 说明某部法律没被加载
    assert len(law_chunks) >= 3000


def test_every_law_file_has_effective_date(law_chunks):
    """生效日期覆盖率：扩语料时踩过「只扫文件头、漏掉文末附则」的坑。"""
    missing = {}
    for chunk in law_chunks:
        if not chunk.metadata.get("effective_date"):
            missing.setdefault(chunk.metadata["file_name"], 0)
            missing[chunk.metadata["file_name"]] += 1
    assert missing == {}, f"以下文件缺生效日期: {missing}"


def test_repealed_laws_are_flagged_and_countable(law_chunks):
    by_file: dict[str, bool] = {}
    for chunk in law_chunks:
        by_file[chunk.metadata["file_name"]] = chunk.metadata["repealed"]

    repealed = {name for name, flag in by_file.items() if flag}
    assert repealed == {
        "合同法（全文·已废止）.txt",
        "婚姻法（全文·已废止）.txt",
        "物权法（全文·已废止）.txt",
        "侵权责任法（全文·已废止）.txt",
        "民法总则（全文·已废止）.txt",
    }
    # 现行法不能被误标
    assert not by_file["民法典合同编（全文）.txt"]
    assert not by_file["劳动合同法（全文）.txt"]


def test_archived_excerpts_are_not_ingested(law_chunks):
    names = {c.metadata["file_name"] for c in law_chunks}
    assert "劳动合同法（节选）.txt" not in names
    assert "合同法（已废止节选）.txt" not in names


def test_chunks_carry_article_numbers(law_chunks):
    """法条块必须带条号，否则引用卡片无法溯源。"""
    no_article = [c for c in law_chunks if not c.metadata.get("article_no")]
    assert no_article == []


def test_meta_json_only_references_existing_files(law_chunks):
    names = {c.metadata["file_name"] for c in law_chunks}
    meta = json.loads((LAW_DIR / "_meta.json").read_text(encoding="utf-8"))
    for key in meta:
        if key.startswith("_"):
            continue
        assert key in names, f"_meta.json 引用了不存在的文件: {key}"


def test_article_counts_match_official_totals(law_chunks):
    """抽查条文数与官方公布的总条数一致（防解析漏条）。"""
    expected = {
        "劳动合同法（全文）.txt": 98,
        "民法典合同编（全文）.txt": 526,
        "公司法（全文）.txt": 266,
        "保险法（全文）.txt": 185,
    }
    for name, total in expected.items():
        count = sum(1 for c in law_chunks if c.metadata["file_name"] == name)
        assert count == total, f"{name} 应为 {total} 条，实际 {count}"


# ---------------------------------------------------------------- 案例 / 合同 / FAQ
CASE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "case_data"
CONTRACT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "contract_data"
FAQ_FILE = Path(__file__).resolve().parent.parent / "data" / "faq" / "faq_seed.json"


@pytest.fixture(scope="module")
def case_chunks():
    return chunk_documents(load_directory(CASE_DIR))


@pytest.fixture(scope="module")
def contract_chunks():
    return chunk_documents(load_directory(CONTRACT_DIR))


def test_case_corpus_has_expected_scale(case_chunks):
    # 3 份手写示例 + 52 篇公开典型案例
    assert len(case_chunks) >= 300


def test_case_docs_keep_source_trace(case_chunks):
    """下载的案例必须能溯源：来源行随正文进入首个父块。"""
    downloaded = [c for c in case_chunks if "LawRefBook" in c.page_content]
    assert len(downloaded) >= 50          # 52 篇公开案例，各贡献至少 1 块
    files = {c.metadata["file_name"] for c in case_chunks}
    assert any(name.startswith(("劳动人事-", "民法典-", "消费购物-")) for name in files)


def test_contract_corpus_has_expected_scale(contract_chunks):
    # 2 份手写示例 + 39 份市场监管总局示范文本
    assert len(contract_chunks) >= 1500


def test_contract_chunks_keep_clause_numbers(contract_chunks):
    """合同按条款切分：绝大多数子块应带条款号，否则引用卡片无法定位。"""
    with_clause = [c for c in contract_chunks if c.metadata.get("clause_no")]
    assert len(with_clause) / len(contract_chunks) >= 0.9


def test_contract_docs_are_official_model_texts(contract_chunks):
    files = {c.metadata["file_name"] for c in contract_chunks}
    official = [f for f in files if "国家工商总局" in f or "市场监管总局" in f or "住房城乡建设部" in f]
    assert len(official) >= 30


def test_contract_access_levels_are_applied(contract_chunks):
    levels = {c.metadata["access_level"] for c in contract_chunks}
    assert "partner" in levels          # 目录默认
    assert "intern" in levels           # _access.json 覆盖


def test_faq_seed_is_valid_json_and_sized():
    items = json.loads(FAQ_FILE.read_text(encoding="utf-8"))
    assert len(items) >= 30
    for item in items:
        assert item["question"].strip()
        assert item["answer"].strip()
        assert item["category"].strip()


def test_faq_questions_are_unique():
    items = json.loads(FAQ_FILE.read_text(encoding="utf-8"))
    questions = [i["question"] for i in items]
    assert len(questions) == len(set(questions))


def test_every_faq_cites_a_statute():
    """每条 FAQ 的答案都应写明法律依据，否则等于无源之言。"""
    items = json.loads(FAQ_FILE.read_text(encoding="utf-8"))
    missing = [i["question"] for i in items if "《" not in i["answer"]]
    assert missing == []


def test_faq_citations_point_to_real_articles():
    """答案里引用的《法律》第X条，必须能在已入库法条中找到对应条号。"""
    items = json.loads(FAQ_FILE.read_text(encoding="utf-8"))
    law_text = "\n".join(c.page_content for c in chunk_documents(load_directory(LAW_DIR)))
    law_names = {p.stem.split("（")[0] for p in LAW_DIR.glob("*.txt")}
    problems = []
    for item in items:
        for match in re.finditer(r"《([^》]+)》第([零一二三四五六七八九十百千]+)条", item["answer"]):
            law, art = match.group(1), f"第{match.group(2)}条"
            # 只校验已入库的法律；司法解释等外部依据跳过（语料里没有）
            if "解释" in law or not any(law in name or name in law for name in law_names):
                continue
            if art not in law_text:
                problems.append(f"{item['question'][:16]}… 引用 {law} {art} 在语料中不存在")
    assert problems == [], problems
