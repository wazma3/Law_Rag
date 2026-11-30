"""环境自检（兼容入口）。

实际实现已合并到 scripts/verify.py，这里保留文件名以兼容文档中的命令。
用法：python scripts/check_env.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.verify import STEPS, step  # noqa: E402


def main() -> None:
    results = [step(name, fn) for name, fn in STEPS.items()]
    print(f"\n{sum(results)}/{len(results)} 项通过")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
