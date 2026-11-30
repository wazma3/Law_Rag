"""校验依赖声明与 .venv 实际安装是否一致。

用法：
    python scripts/check_deps.py

比对 pyproject.toml 与 requirements.txt 里声明的版本，和 importlib.metadata
中实际安装的版本逐条核对。任何不一致都以非 0 退出码结束。
"""
from __future__ import annotations

import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def norm(name: str) -> str:
    """PEP 503 名称归一化：PyMuPDF / pymupdf / pymu-pdf 视为同一个包。"""
    return name.lower().replace("_", "-").replace(".", "-")


def parse_req(line: str) -> tuple[str, str] | None:
    line = line.split("#", 1)[0].strip()
    if not line or line.startswith("-"):
        return None
    if "==" in line:
        name, ver = line.split("==", 1)
        return name.strip(), ver.strip()
    # 未锁版本（如早期 requirements 里的裸包名）：同样要核对是否装了
    if line and not any(ch in line for ch in "=<>!~[ "):
        return line.strip(), ""
    return None


def declared() -> dict[str, tuple[str, str]]:
    """返回 {归一化包名: (原始名, 版本)}，来源合并 pyproject + requirements。"""
    out: dict[str, tuple[str, str]] = {}

    py = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for spec in py["project"]["dependencies"]:
        parsed = parse_req(spec)
        if parsed:
            out[norm(parsed[0])] = parsed

    req_path = ROOT / "requirements.txt"
    if req_path.exists():
        for line in req_path.read_text(encoding="utf-8").splitlines():
            parsed = parse_req(line)
            if parsed:
                out.setdefault(norm(parsed[0]), parsed)
    return out


def main() -> None:
    deps = declared()
    missing: list[str] = []
    mismatched: list[str] = []
    ok = 0

    for key, (name, want) in sorted(deps.items()):
        try:
            have = version(name)
        except PackageNotFoundError:
            missing.append(name)
            continue
        if want and have != want:
            mismatched.append(f"{name}: 声明 {want} / 实装 {have}")
        else:
            ok += 1

    print(f"声明依赖 {len(deps)} 项：一致 {ok}，缺失 {len(missing)}，版本不符 {len(mismatched)}")
    if missing:
        print("\n[缺失]")
        for m in missing:
            print(f"  - {m}")
    if mismatched:
        print("\n[版本不符]")
        for m in mismatched:
            print(f"  - {m}")
    if missing or mismatched:
        sys.exit(1)
    print("\n全部一致。")


if __name__ == "__main__":
    main()
