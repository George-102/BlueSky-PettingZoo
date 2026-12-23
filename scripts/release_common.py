"""发布链公共版本解析与命名（release-002）：默认从 pyproject.toml 读取版本。"""
from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_project_version(root: Path | None = None) -> str:
    base = root or ROOT
    cfg = tomllib.loads((base / "pyproject.toml").read_text(encoding="utf-8"))
    return str(cfg["project"]["version"])


def add_version_arg(parser: argparse.ArgumentParser, root: Path | None = None) -> None:
    parser.add_argument("--version", default=read_project_version(root), help="发布版本号（默认取 pyproject.toml）")


def tag(version: str) -> str:
    return f"v{version}"


def archive_name(version: str) -> str:
    return f"bluesky-pettingzoo-{version}.tar.gz"


def notes_path(version: str, root: Path | None = None) -> Path:
    return (root or ROOT) / "docs" / f"release_notes_{tag(version)}.md"


def zenodo_result_path(version: str, root: Path | None = None) -> Path:
    base = root or ROOT
    name = "zenodo_release.json" if version == "0.1.0" else f"zenodo_release_{tag(version)}.json"
    return base / "results" / name
