"""入库元数据：布尔解析、生效日期抽取、_access.json / _meta.json 覆盖。"""
import json

from app.ingest.loaders import (
    _as_bool,
    _load_access_overrides,
    _load_meta_overrides,
    extract_date,
    extract_effective_date,
    load_directory,
)


def test_as_bool_is_strict():
    # JSON 里写成字符串 "false" 时，bool("false") 会误判为 True
    assert _as_bool(True) is True
    assert _as_bool(False) is False
    assert _as_bool("true") is True
    assert _as_bool("false") is False
    assert _as_bool("0") is False
    assert _as_bool(0) is False


def test_effective_date_prefers_effective_not_passed():
    text = "（2020年5月28日通过，自2021年1月1日起施行）"
    assert extract_effective_date(text) == "2021-01-01"


def test_effective_date_variants():
    assert extract_effective_date("本法自 2024 年 3 月 1 日起施行。") == "2024-03-01"
    assert extract_effective_date("施行日期：2022-10-01") == "2022-10-01"
    assert extract_effective_date("2022年10月1日起实施") == "2022-10-01"


def test_effective_date_returns_none_without_explicit_marker():
    # 只有通过日期时宁可不填，也不能把通过日期当生效日期
    assert extract_effective_date("（2007年6月29日通过，2012年12月28日修正）") is None
    assert extract_effective_date("（2022）沪01民终6789号") is None


def test_extract_date_keeps_any_first_date():
    assert extract_date("（2007年6月29日通过，2012年12月28日修正）") == "2007-06-29"


def test_effective_date_found_in_tail_articles():
    # 多数法律的「本法自X起施行」写在文末附则，只扫文件头会漏
    body = "第一条 示例。" + "（正文）" * 400 + "第九十八条 本法自2011年7月1日起施行。"
    assert extract_effective_date(body) == "2011-07-01"


def test_effective_date_tail_prefers_last_statement():
    # 附则前可能还有「本法施行前已订立……」等历史条款，取最后一条
    body = (
        "第一条 示例。"
        + "（正文）" * 300
        + "第九十七条 本法施行之日前订立的合同继续履行。"
        + "第九十八条 本法自2008年1月1日起施行。"
    )
    assert extract_effective_date(body) == "2008-01-01"


def test_effective_date_head_wins_over_tail():
    # 民法典各编把施行日期写在标题下方，头部命中后不必看文末
    text = "2021年1月1日 施行\n\n第一章 总则\n" + "（正文）" * 400 + "第二百零六条 本法自2017年10月1日起施行。"
    assert extract_effective_date(text) == "2021-01-01"


def test_effective_date_ignores_publication_day_wording():
    # 「自公布之日起施行」没有具体日期，应返回 None 由 _meta.json 校准
    assert extract_effective_date("第五十八条 本法自公布之日起施行。") is None


def test_load_directory_scans_full_text_for_effective_date(tmp_path):
    law_dir = tmp_path / "law_data"
    law_dir.mkdir()
    (law_dir / "长法.txt").write_text(
        "中华人民共和国长法\n第一条 示例。\n"
        + "（条文）" * 500
        + "\n第九十九条 本法自2019年9月1日起施行。",
        encoding="utf-8",
    )

    docs = load_directory(law_dir)

    assert docs[0].metadata["effective_date"] == "2019-09-01"


def test_load_directory_skips_underscore_subdirectories(tmp_path):
    # _superseded 存放被全文取代的节选，不应参与入库
    law_dir = tmp_path / "law_data"
    (law_dir / "_superseded").mkdir(parents=True)
    (law_dir / "全文.txt").write_text("第一条 全文示例。", encoding="utf-8")
    (law_dir / "_superseded" / "节选.txt").write_text("第一条 旧节选。", encoding="utf-8")

    docs = load_directory(law_dir)

    assert [d.metadata["file_name"] for d in docs] == ["全文.txt"]


def test_override_files_are_parsed_and_notes_skipped(tmp_path):
    (tmp_path / "_access.json").write_text(
        json.dumps({"a.txt": "intern"}), encoding="utf-8"
    )
    (tmp_path / "_meta.json").write_text(
        json.dumps({"a.txt": {"effective_date": "2020-01-01", "repealed": True}, "_note": "x"}),
        encoding="utf-8",
    )
    assert _load_access_overrides(tmp_path) == {"a.txt": "intern"}
    assert _load_meta_overrides(tmp_path) == {
        "a.txt": {"effective_date": "2020-01-01", "repealed": True}
    }


def test_load_directory_applies_metadata_overrides(tmp_path):
    law_dir = tmp_path / "law_data"
    law_dir.mkdir()
    (law_dir / "示例法.txt").write_text(
        "中华人民共和国示例法\n（1999年1月1日通过，自2000年1月1日起施行）\n第一条 示例。",
        encoding="utf-8",
    )
    (law_dir / "校准法.txt").write_text(
        "中华人民共和国校准法\n（1999年1月1日通过）\n第一条 示例。",
        encoding="utf-8",
    )
    (law_dir / "_access.json").write_text(
        json.dumps({"示例法.txt": "intern"}), encoding="utf-8"
    )
    (law_dir / "_meta.json").write_text(
        json.dumps(
            {
                "示例法.txt": {"repealed": True},
                "校准法.txt": {"effective_date": "2001-06-01"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    docs = {d.metadata["file_name"]: d for d in load_directory(law_dir)}

    sample = docs["示例法.txt"]
    assert sample.metadata["source"] == "law"
    assert sample.metadata["access_level"] == "intern"       # _access.json 覆盖目录默认值
    assert sample.metadata["repealed"] is True              # _meta.json
    assert sample.metadata["effective_date"] == "2000-01-01"  # 自动抽取

    calibrated = docs["校准法.txt"]
    assert calibrated.metadata["repealed"] is False          # 默认 False
    assert calibrated.metadata["effective_date"] == "2001-06-01"  # 人工校准
