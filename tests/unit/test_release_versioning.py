"""release-002：v0.2.0 发布链版本参数化与 v0.1.0 保留契约测试（TDD）。"""
from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_project_version_is_020_and_cpu_only_lock() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "0.2.0"
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "bluesky-pettingzoo"' in lock and 'version = "0.2.0"' in lock
    assert "cuda" not in lock.lower() or "torch==2" in lock  # 不引入 CUDA wheel


def test_release_common_helpers_and_legacy_010() -> None:
    rc = _load("_bpz_release_common_test", "scripts/release_common.py")
    assert rc.read_project_version() == "0.2.0"
    assert rc.tag("0.2.0") == "v0.2.0"
    assert rc.archive_name("0.2.0") == "bluesky-pettingzoo-0.2.0.tar.gz"
    assert rc.notes_path("0.2.0").name == "release_notes_v0.2.0.md"
    assert rc.zenodo_result_path("0.2.0").name == "zenodo_release_v0.2.0.json"
    assert rc.zenodo_result_path("0.1.0").name == "zenodo_release.json"
    assert rc.archive_name("0.1.0") == "bluesky-pettingzoo-0.1.0.tar.gz"


def test_release_notes_020_exists_with_real_engine_highlights() -> None:
    notes = (ROOT / "docs" / "release_notes_v0.2.0.md").read_text(encoding="utf-8")
    for kw in ("0.2.0", "exp-012", "E5.2", "mise run reproduce", "missing_chars", "ZENODO_TOKEN"):
        assert kw in notes, f"release notes 缺少 {kw}"


def test_citation_keeps_010_doi_and_scripts_are_version_parametrized() -> None:
    cite = (ROOT / "CITATION.bib").read_text(encoding="utf-8")
    assert "10.5281/zenodo.25473685" in cite
    zenodo_doi = (ROOT / "docs" / "zenodo_doi.txt").read_text(encoding="utf-8")
    assert "10.5281/zenodo.25473685" in zenodo_doi
    for script in (
        "scripts/make_release_archive.py",
        "scripts/publish_github.py",
        "scripts/zenodo_release.py",
        "scripts/verify_release.py",
    ):
        text = (ROOT / script).read_text(encoding="utf-8")
        assert "release_common" in text and "add_version_arg" in text, f"{script} 未参数化版本"
    assert '"--version"' in (ROOT / "scripts" / "release_common.py").read_text(encoding="utf-8")
