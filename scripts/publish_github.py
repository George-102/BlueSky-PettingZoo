"""发布指定版本到 GitHub：推送 main 与 <tag> 标签、创建 Release 并上传归档包。

运行前需已登录 gh（`gh auth login`）并完成本地提交与标签：
    mise run release:github
    uv run python scripts/publish_github.py --version 0.2.0
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from release_common import ROOT, add_version_arg, archive_name, notes_path, tag

DEFAULT_REPO = "George-102/BlueSky-PettingZoo"
DESCRIPTION = "PettingZoo Parallel API compliant aircraft-centric multi-agent ATM simulation platform built on BlueSky"


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    print("$", " ".join(cmd))
    return subprocess.run(cmd, cwd=ROOT, check=check, text=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--private", action="store_true", help="创建私有仓库（不推荐，Zenodo 仅归档公开仓库）")
    add_version_arg(parser)
    args = parser.parse_args(argv)
    version = args.version
    tag_name = tag(version)
    archive = ROOT / "dist" / archive_name(version)
    notes = notes_path(version)

    if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip():
        print("working tree is not clean; commit or stash first", file=sys.stderr)
        return 1
    if not archive.exists():
        print(f"missing {archive}; run `mise run release:archive` first", file=sys.stderr)
        return 1
    if not notes.exists():
        print(f"missing release notes {notes}", file=sys.stderr)
        return 1

    remotes = subprocess.run(["git", "remote"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    if "origin" not in remotes:
        vis = "--private" if args.private else "--public"
        run(["gh", "repo", "create", args.repo, vis, "--source=.", "--remote=origin", "--push", "--description", DESCRIPTION])
    else:
        run(["git", "push", "-u", "origin", "main"])
    run(["git", "push", "origin", tag_name])

    existing = subprocess.run(
        ["gh", "release", "view", tag_name, "--repo", args.repo], cwd=ROOT, capture_output=True, text=True
    )
    if existing.returncode != 0:
        run(["gh", "release", "create", tag_name, str(archive), "--repo", args.repo, "--title", f"BlueSky-PettingZoo {tag_name}", "--notes-file", str(notes)])
    else:
        print(f"release {tag_name} already exists; uploading asset if missing")
        assets = subprocess.run(
            ["gh", "release", "view", tag_name, "--repo", args.repo, "--json", "assets", "--jq", ".assets[].name"],
            cwd=ROOT, capture_output=True, text=True,
        ).stdout.split()
        if archive.name not in assets:
            run(["gh", "release", "upload", tag_name, str(archive), "--repo", args.repo])

    url = subprocess.run(
        ["gh", "release", "view", tag_name, "--repo", args.repo, "--json", "url", "--jq", ".url"],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout.strip()
    print(f"GitHub release: {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
