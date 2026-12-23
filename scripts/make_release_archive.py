"""生成发布归档包：git archive HEAD -> dist/bluesky-pettingzoo-<version>.tar.gz。"""
from __future__ import annotations

import argparse
import subprocess
import sys

from release_common import ROOT, add_version_arg, archive_name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    add_version_arg(parser)
    args = parser.parse_args(argv)
    version = args.version
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    out = dist / archive_name(version)
    subprocess.check_call(
        [
            "git",
            "archive",
            "--format=tar.gz",
            f"--prefix=bluesky-pettingzoo-{version}/",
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
