"""分块：法律文本按法条、裁判文书按滑动窗口，其余按中文递归切分。

采用父子块（parent-child）：
- 子块（<=300 字）用于向量匹配，语义粒度细、召回准；
- 父块（<=1200 字）随子块一起存，命中后回填父块给 LLM，上下文完整。
"""
from __future__ import annotations

import re
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownTextSplitter, RecursiveCharacterTextSplitter

from app.core.config import settings
from app.ingest.loaders import ARTICLE_RE, extract_date, split_by_article

# 中文优先分隔符：段落 -> 换行 -> 句号 -> 分号 -> 逗号
_CN_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


def build_splitters() -> tuple[RecursiveCharacterTextSplitter, RecursiveCharacterTextSplitter]:
    parent = RecursiveCharacterTextSplitter(
        chunk_size=settings.PARENT_CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=_CN_SEPARATORS,
        keep_separator=True,
    )
    child = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHILD_CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=_CN_SEPARATORS,
        keep_separator=True,
    )
    return parent, child


def _is_law_doc(doc: Document) -> bool:
    return doc.metadata.get("source") == "law" and bool(ARTICLE_RE.search(doc.page_content))


def _is_case_doc(doc: Document) -> bool:
    return doc.metadata.get("source") == "case"


# 合同示范文本有两种条款编号：中文「第一条」与阿拉伯「8.1」。
# 只认**行首且带分隔**的编号，避免把正文里的「1. 培训方式：」「2. 是否……」这类
# 列表项当成条款边界（实测过宽的正则会把平均块长从 225 字切到 78 字）。
CONTRACT_CLAUSE_RE = re.compile(
    r"^[ \t]*(第[一二三四五六七八九十百千零〇]+条|\d{1,2}\.\d{1,2})[ \t]+(?=\S)",
    re.M,
)


def _is_contract_doc(doc: Document) -> bool:
    """合同模板：有条款编号，但不按「第X条」切（编号风格不统一）。"""
    return doc.metadata.get("source") == "contract" and bool(
        CONTRACT_CLAUSE_RE.search(doc.page_content)
    )


def _chunk_law(doc: Document, parent: RecursiveCharacterTextSplitter) -> list[Document]:
    """法条文档：每 N 条聚成一个父块，父块内再按条生成子块。"""
    articles = split_by_article(doc.page_content)
    if not articles:
        return []

    docs: list[Document] = []
    group: list[tuple[str, str]] = []
    group_chars = 0
    parent_seq = 0

    def flush() -> None:
        nonlocal group, group_chars, parent_seq
        if not group:
            return
        parent_text = "\n".join(text for _, text in group)
        parent_id = f"{doc.metadata.get('file_name', 'law')}#p{parent_seq}"
        parent_seq += 1
        article_nos = [no for no, _ in group]
        for no, text in group:
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        **doc.metadata,
                        "parent_id": parent_id,
                        "parent_content": parent_text,
                        "article_no": no,
                        "article_range": f"{article_nos[0]}-{article_nos[-1]}",
                        "chunk_type": "article",
                    },
                )
            )
        group = []
        group_chars = 0

    for no, text in articles:
        if group_chars + len(text) > settings.PARENT_CHUNK_SIZE and group:
            flush()
        group.append((no, text))
        group_chars += len(text)
    flush()
    return docs


def _chunk_contract(doc: Document, parent: RecursiveCharacterTextSplitter) -> list[Document]:
    """合同模板：按条款边界聚合成父块，子块在条款内切。

    合同示范文本的编号有两种风格（`第一条` 与 `8.1`），直接走通用中文递归会把
    「第X条」切断，导致 87% 的子块拿不到条款号、引用卡片无法定位。
    这里按条款边界分组：父块容纳若干条款，子块不跨条款。
    """
    text = doc.page_content
    matches = list(CONTRACT_CLAUSE_RE.finditer(text))
    if not matches:
        return []

    clauses: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        no = m.group(1).rstrip("。.")
        body = text[m.start():end].strip()
        # 过短的子条款（如只有标题的 2.1）并回上一条款；
        # 但「第X条」是顶层条款，即使只有标题也保留自己的编号
        if len(body) < 40 and clauses and not no.startswith("第"):
            prev_no, prev_body = clauses[-1]
            clauses[-1] = (prev_no, f"{prev_body}\n{body}")
            continue
        if body:
            clauses.append((no, body))

    child = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHILD_CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=_CN_SEPARATORS,
        keep_separator=True,
    )
    docs: list[Document] = []
    group: list[tuple[str, str]] = []
    group_chars = 0
    parent_seq = 0

    def flush() -> None:
        nonlocal group, group_chars, parent_seq
        if not group:
            return
        parent_text = "\n".join(body for _, body in group)
        parent_id = f"{doc.metadata.get('file_name', 'contract')}#p{parent_seq}"
        parent_seq += 1
        for no, body in group:
            for ci, piece in enumerate(child.split_text(body)):
                docs.append(
                    Document(
                        page_content=piece,
                        metadata={
                            **doc.metadata,
                            "parent_id": parent_id,
                            "parent_content": parent_text,
                            "clause_no": no,
                            "chunk_type": "contract_clause",
                            "chunk_index": ci,
                        },
                    )
                )
        group = []
        group_chars = 0

    for no, body in clauses:
        if group_chars + len(body) > settings.PARENT_CHUNK_SIZE and group:
            flush()
        group.append((no, body))
        group_chars += len(body)
    flush()
    return docs


def _chunk_case(doc: Document, parent: RecursiveCharacterTextSplitter) -> list[Document]:
    """裁判文书：滑动窗口父块 + 子块，保留案号/法院/日期元数据。"""
    text = doc.page_content
    # 案号格式多样：沪01民终6789号 / 京0105民初12345号 / 最高法民申1234号，
    # 法院代字里可能夹数字，不能用「汉字+数字+号」硬匹配。
    case_no = re.search(r"[（(]\s*\d{4}\s*[）)]\s*[^\s，。；、]{2,30}号", text)
    court = re.search(r"([一-龥]{2,20}人民法院)", text)
    base_meta = {
        **doc.metadata,
        "case_no": case_no.group(0) if case_no else "",
        "court": court.group(1) if court else "",
        "judge_date": extract_date(text) or "",
    }
    parents = parent.split_text(text)
    docs: list[Document] = []
    for pi, parent_text in enumerate(parents):
        parent_id = f"{doc.metadata.get('file_name', 'case')}#p{pi}"
        # 子块按滑动窗口（chunk_size=512, overlap=64）
        start, step = 0, settings.CHILD_CHUNK_SIZE - settings.CHUNK_OVERLAP
        ci = 0
        while start < len(parent_text):
            piece = parent_text[start : start + settings.CHILD_CHUNK_SIZE].strip()
            if piece:
                docs.append(
                    Document(
                        page_content=piece,
                        metadata={
                            **base_meta,
                            "parent_id": parent_id,
                            "parent_content": parent_text,
                            "chunk_type": "case_window",
                            "window_index": ci,
                        },
                    )
                )
            start += max(step, 1)
            ci += 1
    return docs


def chunk_documents(documents: Iterable[Document]) -> list[Document]:
    parent, child = build_splitters()
    md_parent = MarkdownTextSplitter(
        chunk_size=settings.PARENT_CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP
    )
    md_child = MarkdownTextSplitter(
        chunk_size=settings.CHILD_CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP
    )

    result: list[Document] = []
    for doc in documents:
        if _is_law_doc(doc):
            result.extend(_chunk_law(doc, parent))
            continue
        if _is_case_doc(doc):
            result.extend(_chunk_case(doc, parent))
            continue
        if _is_contract_doc(doc):
            contract_docs = _chunk_contract(doc, parent)
            if contract_docs:
                result.extend(contract_docs)
                continue

        is_md = str(doc.metadata.get("file_path", "")).lower().endswith(".md")
        p_splitter = md_parent if is_md else parent
        c_splitter = md_child if is_md else child
        for pi, parent_text in enumerate(p_splitter.split_text(doc.page_content)):
            parent_id = f"{doc.metadata.get('file_name', 'doc')}#p{pi}"
            for ci, piece in enumerate(c_splitter.split_text(parent_text)):
                result.append(
                    Document(
                        page_content=piece,
                        metadata={
                            **doc.metadata,
                            "parent_id": parent_id,
                            "parent_content": parent_text,
                            "chunk_type": "text",
                            "chunk_index": ci,
                        },
                    )
                )
    return result
