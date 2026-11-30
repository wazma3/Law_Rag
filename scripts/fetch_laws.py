"""从 LawRefBook/Laws（GitHub 开源法条库）下载指定法律，转成入库用 .txt。

用法：
    python scripts/fetch_laws.py            # 下载 MANIFEST 里的全部法律
    python scripts/fetch_laws.py --dry-run  # 只打印将要下载的文件

设计要点
- 只取**法条原文**：法律法规属《著作权法》第五条排除的官方文件，可自由使用；
  脚本同时在文件头写入来源与仓库 commit，便于追溯；
- 幂等：已存在且内容相同的文件跳过，不覆盖人工改动；
- 不做任何改写：正文原样保留，只去掉仓库的 frontmatter 与 HTML 注释；
- 下载失败不静默：逐条报告，最后以非 0 退出码结束。

目录约定
- 目标目录默认 `data/raw/law_data/`，文件名形如 `民法典合同编（全文）.txt`；
- 需要人工校准生效日期的，往该目录 `_meta.json` 里加一条即可（见 loaders）。
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RAW_BASE = "https://raw.githubusercontent.com/LawRefBook/Laws/master"
API_BASE = "https://api.github.com/repos/LawRefBook/Laws/commits/master"
TIMEOUT = 30

# (仓库内路径, 输出文件名)
MANIFEST = [
    ("民法典/合同编.md", "民法典合同编（全文）.txt"),
    ("民法典/婚姻家庭编.md", "民法典婚姻家庭编（全文）.txt"),
    ("民法典/侵权责任编.md", "民法典侵权责任编（全文）.txt"),
    ("民法典/继承编.md", "民法典继承编（全文）.txt"),
    ("民法典/物权编.md", "民法典物权编（全文）.txt"),
    ("民法典/总则.md", "民法典总则编（全文）.txt"),
    ("社会法/劳动合同法(2012-12-28).md", "劳动合同法（全文）.txt"),
    ("社会法/劳动法(2018-12-29).md", "劳动法（全文）.txt"),
    ("社会法/社会保险法(2018-12-29).md", "社会保险法（全文）.txt"),
    ("社会法/就业促进法(2015-04-24).md", "就业促进法（全文）.txt"),
    ("社会法/工会法(2021-12-24).md", "工会法（全文）.txt"),
    ("社会法/安全生产法(2021-06-10).md", "安全生产法（全文）.txt"),
    ("民法商法/公司法(2023-12-29).md", "公司法（全文）.txt"),
    ("民法商法/保险法(2015-04-24).md", "保险法（全文）.txt"),
    ("民法商法/合伙企业法(2006-08-27).md", "合伙企业法（全文）.txt"),
    ("民法商法/企业破产法(2006-08-27).md", "企业破产法（全文）.txt"),
    ("民法商法/信托法(2001-04-28).md", "信托法（全文）.txt"),
    ("民法商法/合同法(1999-03-15).md", "合同法（全文·已废止）.txt"),
    ("民法商法/婚姻法(2001-04-28).md", "婚姻法（全文·已废止）.txt"),
    ("民法商法/侵权责任法(2009-12-26).md", "侵权责任法（全文·已废止）.txt"),
    ("民法商法/物权法(2007-03-16).md", "物权法（全文·已废止）.txt"),
    ("民法商法/民法总则(2017-03-15).md", "民法总则（全文·已废止）.txt"),
]


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "LegalMind-ingest/1.0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.read().decode("utf-8")


def fetch_commit() -> str:
    try:
        data = json.loads(fetch(API_BASE))
        return data["sha"][:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def clean(text: str) -> str:
    """去掉仓库的 frontmatter 与 HTML 注释，保留法条正文。"""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            text = parts[2]
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("<!--")]
    # 仓库里用 `# 中华人民共和国民法典` + `# 合同编` 两级标题，压平成一行标题
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# "):
            out.append(stripped[2:].strip())
        elif stripped.startswith("## ") or stripped.startswith("### "):
            out.append(stripped.lstrip("#").strip())
        else:
            out.append(line.rstrip())
    return "\n".join(out).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="下载开源法条库中的指定法律")
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "raw" / "law_data"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = "unknown" if args.dry_run else fetch_commit()
    print(f"数据源：LawRefBook/Laws @ {commit}")

    ok = skipped = failed = 0
    for repo_path, filename in MANIFEST:
        target = out_dir / filename
        url = f"{RAW_BASE}/{urllib.parse.quote(repo_path)}"
        if args.dry_run:
            print(f"[dry-run] {repo_path} -> {filename}")
            continue
        try:
            body = clean(fetch(url))
        except urllib.error.HTTPError as exc:
            print(f"[失败] {repo_path}: HTTP {exc.code}")
            failed += 1
            continue
        except Exception as exc:  # noqa: BLE001
            print(f"[失败] {repo_path}: {exc}")
            failed += 1
            continue

        header = f"来源：LawRefBook/Laws（{commit}） {repo_path}\n\n"
        content = header + body
        if target.exists() and target.read_text(encoding="utf-8") == content:
            print(f"[跳过] {filename}（内容未变）")
            skipped += 1
            continue
        target.write_text(content, encoding="utf-8")
        articles = sum(1 for ln in body.splitlines() if ln.startswith("第") and "条" in ln[:20])
        print(f"[完成] {filename}（{len(body)} 字，约 {articles} 条）")
        ok += 1

    print(f"\n完成 {ok}，跳过 {skipped}，失败 {failed}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
