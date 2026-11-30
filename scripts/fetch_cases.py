"""从 LawRefBook/Laws 的「案例」目录下载典型案例。

用法：
    python scripts/fetch_cases.py            # 下载全部案例
    python scripts/fetch_cases.py --dry-run

数据说明
- 来源：LawRefBook/Laws（开源法条库，案例栏目来自公开发布的典型案例/指导案例解读）；
- 案例正文含「基本案情 / 裁判要旨 / 适用解析」，**不含真实案号**
  （公开解读类文章通常隐去案号），入库后 `case_no` 为空属于预期；
- 幂等：内容未变跳过；文件头写入来源 commit，便于追溯。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RAW_BASE = "https://raw.githubusercontent.com/LawRefBook/Laws/master"
CONTENTS_API = "https://api.github.com/repos/LawRefBook/Laws/contents"
COMMIT_API = "https://api.github.com/repos/LawRefBook/Laws/commits/master"
TIMEOUT = 40
CASE_DIR = "案例"


def fetch(url: str, timeout: int = TIMEOUT, retries: int = 5) -> str:
    """带重试的 GET。GitHub 偶发 chunked 传输中断（IncompleteRead）。"""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "LegalMind-ingest/1.0", "Accept-Encoding": "identity"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8")
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1 + attempt * 2)
    raise RuntimeError(f"下载失败（重试 {retries} 次）: {url}: {last}")


def list_case_files() -> list[str]:
    """逐个子目录列文件。

    不用 git/trees?recursive=1：整树响应约 4MB，本网络下多次 IncompleteRead，
    按目录取 contents 每次只有几 KB，稳定得多。
    """
    files: list[str] = []
    for entry in json.loads(fetch(f"{CONTENTS_API}/{urllib.parse.quote(CASE_DIR)}")):
        if entry["type"] != "dir":
            continue
        for item in json.loads(fetch(f"{CONTENTS_API}/{urllib.parse.quote(entry['path'], safe='/')}")):
            name = item["name"]
            if item["type"] == "file" and name.endswith(".md") and not name.endswith("_index.md"):
                files.append(item["path"])
        time.sleep(0.3)   # 未认证 API 限流 60 次/小时，留余量
    return files


def clean(text: str) -> str:
    """去掉 frontmatter 与 HTML 注释，把 `#` 标题压成普通行。"""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            text = parts[2]
    out: list[str] = []
    for line in text.splitlines():
        if line.strip().startswith("<!--"):
            continue
        stripped = line.strip()
        if stripped.startswith("#"):
            out.append(stripped.lstrip("#").strip())
        else:
            out.append(line.rstrip())
    return "\n".join(out).strip() + "\n"


def safe_name(repo_path: str) -> str:
    """`案例/劳动人事/xxx.md` -> `劳动人事-xxx.txt`（保留分类前缀，便于溯源）。"""
    parts = repo_path[len(CASE_DIR) + 1:].split("/")
    category = parts[0] if len(parts) > 1 else ""
    stem = Path(parts[-1]).stem
    name = f"{category}-{stem}" if category else stem
    # Windows 文件名限制
    return name.replace("/", "-").replace("\\", "-")[:120] + ".txt"


def main() -> None:
    parser = argparse.ArgumentParser(description="下载典型案例")
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "raw" / "case_data"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = list_case_files()
    print(f"找到 {len(files)} 篇案例")
    if args.dry_run:
        for path in files[:10]:
            print("  ", path, "->", safe_name(path))
        print("  ..." if len(files) > 10 else "")
        return

    commit = "unknown"
    try:
        commit = json.loads(fetch(COMMIT_API))["sha"][:12]
    except Exception:  # noqa: BLE001
        pass

    ok = skipped = failed = 0
    for repo_path in files:
        target = out_dir / safe_name(repo_path)
        url = f"{RAW_BASE}/{urllib.parse.quote(repo_path)}"
        try:
            body = clean(fetch(url))
        except Exception as exc:  # noqa: BLE001  网络抖动不应中断整批
            print(f"[失败] {repo_path}: {exc}")
            failed += 1
            continue
        header = f"来源：LawRefBook/Laws（{commit}） {repo_path}\n\n"
        content = header + body
        if target.exists() and target.read_text(encoding="utf-8") == content:
            skipped += 1
            continue
        target.write_text(content, encoding="utf-8")
        print(f"[完成] {target.name}（{len(body)} 字）")
        ok += 1

    print(f"\n完成 {ok}，跳过 {skipped}，失败 {failed}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
