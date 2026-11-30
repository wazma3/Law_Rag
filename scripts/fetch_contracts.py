"""从国家市场监督管理总局「合同示范文本库」下载合同示范文本。

用法：
    python scripts/fetch_contracts.py --dry-run
    python scripts/fetch_contracts.py                 # 按 KEYWORDS 抓取
    python scripts/fetch_contracts.py --keyword 租赁  # 自定义关键词

数据说明
- 来源：https://htsfwb.samr.gov.cn/ ，市场监管部门制定发布的**合同示范文本**，
  按使用说明「当事人可以参照各类合同示范文本订立合同」，公开可查、可用于业务；
- 只抓官方示范文本，不抓第三方商业模版，避免版权风险；
- 站点是 ASP.NET + 前端渲染，这里用两个公开接口：
    GET /api/content/SearchTemplates?key=...&p=N&loc=false    列表
    GET /View?id=<guid>                                       正文（HTML）
- 正文 HTML 用标准库提取，保留「第X条」结构；
- 幂等：内容未变跳过；文件头写入来源 URL 与抓取日期。
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BASE = "https://htsfwb.samr.gov.cn"
SEARCH_API = f"{BASE}/api/content/SearchTemplates"
TIMEOUT = 40

# 与现有语料互补的类别：买卖 / 租赁 / 服务 / 借款
KEYWORDS = ["买卖合同", "租赁", "服务", "借款", "承揽", "建设工程"]


def fetch(url: str, retries: int = 4) -> str:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0 LegalMind-ingest", "Accept-Encoding": "identity"}
            )
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                return resp.read().decode("utf-8")
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1 + attempt)
    raise RuntimeError(f"下载失败: {url}: {last}")


def search(keyword: str, page: int = 1) -> dict:
    url = f"{SEARCH_API}?{urllib.parse.urlencode({'key': keyword, 'p': page, 'loc': 'false'})}"
    return json.loads(fetch(url))


def html_to_text(fragment: str) -> str:
    """<div>…</div> 转为纯文本，块级标签换行，保留条文结构。"""
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", fragment, flags=re.S | re.I)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</(div|p|tr|li|h[1-6])>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_lib.unescape(text).replace("　", " ").replace("\xa0", " ")
    lines = [ln.strip() for ln in text.splitlines()]
    # 去掉连续空行
    out: list[str] = []
    for line in lines:
        if line or (out and out[-1]):
            out.append(line)
    return "\n".join(out).strip() + "\n"


def extract_body(page_html: str) -> str:
    m = re.search(r'<div class="samr-view-content">(.*?)</div>\s*</div>\s*</div>', page_html, re.S)
    if not m:
        m = re.search(r'<div class="samr-view-content">(.*)', page_html, re.S)
    return html_to_text(m.group(1)) if m else ""


def safe_name(title: str) -> str:
    name = re.sub(r'[\\/:*?"<>|]', "", title).strip()
    return name[:100] + ".txt"


def main() -> None:
    parser = argparse.ArgumentParser(description="下载市场监管总局合同示范文本")
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "raw" / "contract_data"))
    parser.add_argument("--keyword", action="append", help="自定义关键词，可重复")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=40, help="最多下载多少份")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keywords = args.keyword or KEYWORDS

    candidates: dict[str, str] = {}   # id -> title
    for kw in keywords:
        try:
            data = search(kw)
        except Exception as exc:  # noqa: BLE001
            print(f"[搜索失败] {kw}: {exc}")
            continue
        for item in data.get("Data", []):
            candidates[item["Id"]] = item["Title"]
        print(f"关键词「{kw}」命中 {data.get('Total')}，累计候选 {len(candidates)}")
        time.sleep(0.5)

    print(f"\n候选合同 {len(candidates)} 份")
    if args.dry_run:
        for cid, title in list(candidates.items())[:15]:
            print("  ", title)
        return

    ok = skipped = failed = 0
    for cid, title in list(candidates.items())[: args.limit]:
        target = out_dir / safe_name(title)
        url = f"{BASE}/View?id={cid}"
        try:
            body = extract_body(fetch(url))
        except Exception as exc:  # noqa: BLE001
            print(f"[失败] {title}: {exc}")
            failed += 1
            continue
        if len(body) < 200:
            print(f"[跳过] {title}: 正文过短（{len(body)} 字）")
            failed += 1
            continue
        content = f"来源：国家市场监督管理总局合同示范文本库 {url}\n抓取日期：{date.today().isoformat()}\n\n{body}"
        if target.exists() and target.read_text(encoding="utf-8") == content:
            skipped += 1
            continue
        target.write_text(content, encoding="utf-8")
        print(f"[完成] {target.name}（{len(body)} 字）")
        ok += 1
        time.sleep(0.5)

    print(f"\n完成 {ok}，跳过 {skipped}，失败 {failed}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
