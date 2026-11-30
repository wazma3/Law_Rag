"""文档解析：多格式 → 统一 Document（含业务元数据）。

支持 PDF / DOCX / PPTX / MD / TXT / 图片。
法律场景关键：法条按「条」切分、裁判文书按滑动窗口切分。
"""
from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path
from typing import Iterable, Iterator

from langchain_core.documents import Document

from app.core.config import settings
from app.core.logging import logger

# 业务域 -> 目录名后缀映射（law_data -> law）
DOMAIN_SUFFIX = "_data"


def _load_txt(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [Document(page_content=text, metadata={"file_path": str(path)})]


def _load_md(path: Path) -> list[Document]:
    """Markdown 直读，避免依赖 unstructured（其 PDF 依赖链很重）。"""
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [Document(page_content=text, metadata={"file_path": str(path)})]


def _load_pdf(path: Path) -> list[Document]:
    """PyMuPDF 抽文本；扫描页（文字 < 40 字）走 OCR 兜底。"""
    import fitz

    docs: list[Document] = []
    with fitz.open(str(path)) as pdf:
        for page_no, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if len(text) < 40:  # 疑似扫描件
                try:
                    pix = page.get_pixmap(dpi=180)
                    text = _ocr_image_bytes(pix.tobytes("png"))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("PDF 第 %s 页 OCR 失败: %s", page_no, exc)
            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"file_path": str(path), "page": page_no},
                    )
                )
    return docs


_OCR_ENGINE = None


def _ocr_image_bytes(raw: bytes) -> str:
    import io

    import numpy as np
    from PIL import Image

    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    img = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    result, _ = _OCR_ENGINE(img)
    return "\n".join(item[1] for item in result) if result else ""


def _load_img(path: Path) -> list[Document]:
    text = _ocr_image_bytes(path.read_bytes())
    return [Document(page_content=text, metadata={"file_path": str(path)})]


def _load_docx(path: Path) -> list[Document]:
    """按文档流顺序遍历段落和表格。"""
    from docx import Document as DocxDocument
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = DocxDocument(str(path))
    blocks: list[str] = []

    def iter_block_items(parent):
        from docx.oxml.ns import qn

        body = parent.element.body
        for child in body.iterchildren():
            if child.tag == qn("w:p"):
                yield Paragraph(child, parent)
            elif child.tag == qn("w:tbl"):
                yield Table(child, parent)

    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            if block.text.strip():
                blocks.append(block.text.strip())
        else:  # Table
            for row in block.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                blocks.append(" | ".join(c for c in cells if c))
    return [Document(page_content="\n".join(blocks), metadata={"file_path": str(path)})]


def _load_pptx(path: Path) -> list[Document]:
    from pptx import Presentation

    prs = Presentation(str(path))
    slides: list[str] = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in sorted(slide.shapes, key=lambda s: (s.top, s.left)):
            if shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    parts.append(text)
            elif shape.has_table:
                for row in shape.table.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells))
        if parts:
            slides.append(f"【第 {idx} 页】\n" + "\n".join(parts))
    return [Document(page_content="\n\n".join(slides), metadata={"file_path": str(path)})]


LOADERS = {
    ".txt": _load_txt,
    ".md": _load_md,
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".pptx": _load_pptx,
    ".ppt": _load_pptx,
    ".png": _load_img,
    ".jpg": _load_img,
    ".jpeg": _load_img,
}


def _load_access_overrides(directory: Path) -> dict[str, str]:
    """目录内可选的 `_access.json`：按文件名覆盖默认密级。

    格式：{"文件名.txt": "partner"}。用于同一业务域内做**行级**权限，
    而不是整库一个密级（整库一个值只是 Collection 级隔离）。
    """
    path = Path(directory) / "_access.json"
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.error("读取权限覆盖表失败 %s: %s", path, exc)
        return {}
    return {str(k): str(v) for k, v in raw.items()}


def _as_bool(value) -> bool:
    """严格解析布尔值：避免 JSON 里写成字符串 "false" 被 bool() 误判为 True。"""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "是"}


def _load_meta_overrides(directory: Path) -> dict[str, dict]:
    """目录内可选的 `_meta.json`：按文件名人工校准元数据。

    格式：{"文件名.txt": {"effective_date": "2008-01-01", "repealed": true}}。
    用于代码抽不到的业务事实：施行日期、废止状态等。
    """
    path = Path(directory) / "_meta.json"
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.error("读取元数据校准表失败 %s: %s", path, exc)
        return {}
    return {
        str(k): v for k, v in raw.items()
        if isinstance(v, dict) and not str(k).startswith("_")
    }


def load_directory(directory: Path) -> list[Document]:
    """递归加载目录，按子目录名推断业务域。"""
    directory = Path(directory)
    documents: list[Document] = []
    for root, dirs, files in os.walk(directory):
        # `_` 前缀目录是归档/辅助目录（如 _superseded 存放被全文取代的节选），
        # 与 `_access.json` / `_meta.json` 同一约定，不参与入库
        dirs[:] = [d for d in dirs if not d.startswith("_")]
        domain = Path(root).name.replace(DOMAIN_SUFFIX, "") or "law"
        default_level = settings.ACCESS_BY_SOURCE.get(domain, "public")
        overrides = _load_access_overrides(Path(root))
        meta_overrides = _load_meta_overrides(Path(root))
        for filename in sorted(files):
            if filename.startswith("_"):
                continue  # _access.json 等辅助文件
            path = Path(root) / filename
            loader = LOADERS.get(path.suffix.lower())
            if loader is None:
                logger.warning("跳过不支持的文件: %s", path)
                continue
            try:
                loaded = loader(path)
            except Exception as exc:  # noqa: BLE001
                logger.error("加载失败 %s: %s", path, exc)
                continue
            level = overrides.get(filename, default_level)
            file_meta = meta_overrides.get(filename, {})
            # 生效日期优先取人工校准，其次从正文抽取（同一文件的各页/各段共享）。
            # 必须传全文：施行日期常写在文末附则，截断成文件头会永远抽不到
            full_text = "\n".join(d.page_content for d in loaded)
            effective_date = str(
                file_meta.get("effective_date") or extract_effective_date(full_text) or ""
            )
            # 废止状态无法从正文可靠推断，只能由 _meta.json / 外部效力表标注
            repealed = _as_bool(file_meta.get("repealed", False))
            for doc in loaded:
                doc.metadata.update(
                    {
                        "source": domain,
                        "file_name": filename,
                        "file_path": str(path),
                        "timestamp": date.today().isoformat(),
                        # 行级权限：目录默认密级，可被 _access.json 按文件覆盖
                        "access_level": level,
                        # 时效：只认明确的施行/生效表述，可由 _meta.json 校准
                        "effective_date": effective_date,
                        # 废止：人工标注，检索时默认过滤
                        "repealed": repealed,
                    }
                )
            documents.extend(loaded)
            logger.info(
                "已加载 %s（%s 段，access_level=%s，effective_date=%s，repealed=%s）",
                path.name, len(loaded), level, effective_date or "-", repealed,
            )
    return documents


# ---------------------------------------------------------------- 法条结构化
ARTICLE_RE = re.compile(r"^\s*(第[一二三四五六七八九十百千零〇\d]+条)\s*", re.M)


def split_by_article(text: str) -> list[tuple[str, str]]:
    """按「第X条」切分，返回 [(条号, 条文)]。

    法律文本是天然的语义单元，按条切分不会把一条法条劈成两半。
    """
    matches = list(ARTICLE_RE.finditer(text))
    if not matches:
        return []
    chunks: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunks.append((match.group(1), text[start:end].strip()))
    return chunks


# ---------------------------------------------------------------- 日期抽取
# 法规头部常同时出现「通过日期」与「施行日期」，两者不能混为一谈：
#   民法典（2020年5月28日通过，自2021年1月1日起施行）
DATE_PATTERN = r"(?:19|20)\d{2}\s*[年\-./]\s*\d{1,2}\s*[月\-./]\s*\d{1,2}\s*日?"
DATE_RE = re.compile(DATE_PATTERN)
_EFFECTIVE_PATTERNS = (
    re.compile(rf"自\s*({DATE_PATTERN})\s*起\s*(?:施行|生效|实施)"),
    re.compile(rf"({DATE_PATTERN})\s*起\s*(?:施行|生效|实施)"),
    re.compile(rf"(?:施行|生效|实施)(?:日期)?\s*[:：]\s*({DATE_PATTERN})"),
    # 「2021年1月1日 施行」：部分法条库把施行日期单独一行写在标题下方
    re.compile(rf"({DATE_PATTERN})\s*(?:施行|生效|实施)\s*$", re.M),
)
_YMD_RE = re.compile(r"((?:19|20)\d{2})\D{1,3}(\d{1,2})\D{1,3}(\d{1,2})")
# 附则一般在一部法律的最后几条，留 1500 字足够覆盖
_TAIL_WINDOW = 1500


def _to_iso_date(raw: str) -> str:
    """2021年1月1日 / 2021-01-01 -> 2021-01-01，便于前端统一展示与排序。"""
    m = _YMD_RE.search(raw)
    if not m:
        return raw.strip()
    year, month, day = m.groups()
    return f"{year}-{int(month):02d}-{int(day):02d}"


def extract_date(text: str, window: int = 400) -> str | None:
    """取文本开头 window 字内的第一个日期（ISO 格式）。"""
    m = DATE_RE.search(text[:window])
    return _to_iso_date(m.group(0)) if m else None


def extract_effective_date(text: str, window: int = 400) -> str | None:
    """抽取「生效日期」，只认明确的施行/生效表述。

    查找顺序（先准后宽）：
    1. 文件头部 window 字内（民法典各编把「2021年1月1日 施行」写在标题下方）；
    2. **文末附则**（多数法律的「本法自X年X月X日起施行」在最后一条）。
       这一步是扩语料时发现的：只扫头部会漏掉除民法典外的全部法律。

    不用「通过日期」兜底：把 2020-05-28 当成民法典的生效日期是错误信息。
    抽取不到时留空，由目录内 `_meta.json` 人工校准（见 load_directory）。
    「本法自公布之日起施行」这类无具体日期的表述同样留空。
    """
    head = text[:window]
    for pattern in _EFFECTIVE_PATTERNS:
        m = pattern.search(head)
        if m:
            return _to_iso_date(m.group(1))

    tail = text[-_TAIL_WINDOW:]
    for pattern in _EFFECTIVE_PATTERNS[:3]:  # 第 4 条是「日期 施行」单行式，只用于文件头
        matches = list(pattern.finditer(tail))
        if matches:
            # 取附则中**最后**一条施行表述：前面可能有「本法施行前」等历史条款
            return _to_iso_date(matches[-1].group(1))
    return None


def iter_documents(directory: Path | None = None) -> Iterator[Document]:
    yield from load_directory(directory or settings.DATA_DIR)
