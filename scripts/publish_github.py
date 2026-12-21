"""发布 v0.1.0 到 GitHub：创建公开仓库、推送 main 与 v0.1.0 标签、创建 Release。

运行前需已登录 gh（`gh auth login`）并完成本地提交与标签：
    mise run release:github
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "George-102/BlueSky-PettingZoo"
TAG = "v0.1.0"
ARCHIVE = ROOT / "dist" / f"bluesky-pettingzoo-{TAG.lstrip('v')}.tar.gz"
NOTES = ROOT / "docs" / f"release_notes_{TAG}.md"
DESCRIPTION = "PettingZoo Parallel API compliant aircraft-centric multi-agent ATM simulation platform built on BlueSky"


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    print("$", " ".join(cmd))
    return subprocess.run(cmd, cwd=ROOT, check=check, text=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--private", action="store_true", help="创建私有仓库（不推荐，Zenodo 仅归档公开仓库）")
    args = parser.parse_args()

    if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip():
        print("working tree is not clean; commit or stash first", file=sys.stderr)
        return 1
    if not ARCHIVE.exists():
        print(f"missing {ARCHIVE}; run `mise run release:archive` first", file=sys.stderr)
        return 1

    remotes = subprocess.run(["git", "remote"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    if "origin" not in remotes:
        vis = "--private" if args.private else "--public"
        run(["gh", "repo", "create", args.repo, vis, "--source=.", "--remote=origin", "--push", "--description", DESCRIPTION])
    else:
        run(["git", "push", "-u", "origin", "main"])
    run(["git", "push", "origin", TAG])

    existing = subprocess.run(
        ["gh", "release", "view", TAG, "--repo", args.repo], cwd=ROOT, capture_output=True, text=True
    )
    if existing.returncode != 0:
        run(["gh", "release", "create", TAG, str(ARCHIVE), "--repo", args.repo, "--title", f"BlueSky-PettingZoo {TAG}", "--notes-file", str(NOTES)])
    else:
        print(f"release {TAG} already exists; uploading asset if missing")
        assets = subprocess.run(
            ["gh", "release", "view", TAG, "--repo", args.repo, "--json", "assets", "--jq", ".assets[].name"],
            cwd=ROOT, capture_output=True, text=True,
        ).stdout.split()
        if ARCHIVE.name not in assets:
            run(["gh", "release", "upload", TAG, str(ARCHIVE), "--repo", args.repo])

    url = subprocess.run(
        ["gh", "release", "view", TAG, "--repo", args.repo, "--json", "url", "--jq", ".url"],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout.strip()
    print(f"GitHub release: {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
