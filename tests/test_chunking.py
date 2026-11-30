"""分块：法条按条切分、父子块元数据、判决案号抽取。"""
from langchain_core.documents import Document

from app.ingest.splitter import chunk_documents, split_by_article


def test_split_by_article():
    text = "第一条 甲。\n第二条 乙。\n第三条 丙。"
    assert split_by_article(text) == [
        ("第一条", "第一条 甲。"),
        ("第二条", "第二条 乙。"),
        ("第三条", "第三条 丙。"),
    ]


def test_law_chunks_keep_parent_and_metadata():
    doc = Document(
        page_content="第一条 甲。\n第二条 乙。\n第三条 丙。",
        metadata={
            "source": "law",
            "file_name": "示例法.txt",
            "effective_date": "2021-01-01",
            "repealed": False,
            "access_level": "public",
        },
    )
    chunks = chunk_documents([doc])

    assert len(chunks) == 3
    assert {c.metadata["article_no"] for c in chunks} == {"第一条", "第二条", "第三条"}
    # 同一父块：去重时才能回填完整上下文
    assert len({c.metadata["parent_id"] for c in chunks}) == 1
    assert "第三条" in chunks[0].metadata["parent_content"]
    # 入库元数据必须完整透传
    for chunk in chunks:
        assert chunk.metadata["effective_date"] == "2021-01-01"
        assert chunk.metadata["repealed"] is False
        assert chunk.metadata["access_level"] == "public"


def test_case_chunk_extracts_case_no_with_digits():
    # 法院代字里夹数字（沪01），旧正则 [一-龥]{1,6}\d+号 匹配不到
    doc = Document(
        page_content=(
            "上海市第一中级人民法院\n民事判决书\n（2022）沪01民终6789号\n\n"
            "本院认为，本案争议焦点为双方约定的借款利率是否超过司法保护上限。" * 10
        ),
        metadata={"source": "case", "file_name": "案例.txt"},
    )
    chunks = chunk_documents([doc])

    assert chunks
    assert chunks[0].metadata["case_no"] == "（2022）沪01民终6789号"
    assert chunks[0].metadata["court"] == "上海市第一中级人民法院"


def test_contract_chunks_by_clause_number():
    # 合同示范文本有两种编号：第一条 / 8.1；切分后必须保留 clause_no
    doc = Document(
        page_content=(
            "租赁合同\n\n"
            "第一条 租赁物\n甲方将房屋出租给乙方使用，租赁期限一年。\n"
            + "（条款正文）" * 20
            + "\n\n第二条 租金及支付\n"
            + "2.1 月租金为人民币 5000 元，按月支付。\n"
            + "2.2 乙方逾期支付租金的，每逾期一日按应付金额的 0.05% 支付违约金。\n"
            + "（条款正文）" * 10
        ),
        metadata={"source": "contract", "file_name": "租赁合同.txt"},
    )
    chunks = chunk_documents([doc])

    assert chunks
    assert all(c.metadata["chunk_type"] == "contract_clause" for c in chunks)
    clause_nos = {c.metadata["clause_no"] for c in chunks}
    assert {"第一条", "第二条"} <= clause_nos   # 允许 2.1/2.2 这类子条款
    # 条款内再切时也不能丢 clause_no
    assert all(c.metadata["clause_no"] for c in chunks)
