"""生成 v0.1.0 发布归档包：git archive HEAD -> dist/bluesky-pettingzoo-0.1.0.tar.gz。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

VERSION = "0.1.0"
ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    out = dist / f"bluesky-pettingzoo-{VERSION}.tar.gz"
    subprocess.check_call(
        [
            "git",
            "archive",
            "--format=tar.gz",
            f"--prefix=bluesky-pettingzoo-{VERSION}/",
            "-o",
            str(out),
            "HEAD",
        ],
        cwd=ROOT,
    )
    print(f"archive written: {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
