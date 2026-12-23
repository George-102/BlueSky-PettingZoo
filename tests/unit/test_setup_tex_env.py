"""infra-004：用户态 TinyTeX 一键环境准备脚本单元测试。"""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def setup_mod():
    return _load("_setup_tex_env_test", "scripts/setup_tex_env.py")


def test_parse_missing_tex_files_dedup_and_filter(setup_mod) -> None:
    out = (
        "! LaTeX Error: File `balance.sty' not found.\n"
        "something else\n"
        "! LaTeX Error: File `balance.sty' not found.\n"
        "! LaTeX Error: File `cas-dc.cls' not found.\n"
        "File `figure1.pdf' not found\n"
    )
    assert setup_mod.parse_missing_tex_files(out) == ["balance.sty", "cas-dc.cls"]


def test_parse_tlmgr_candidates_excludes_paths(setup_mod) -> None:
    out = (
        "tlmgr: package repository https://example.org/CTAN/systems/texlive/tlnet\n"
        "preprint:\n"
        "  texmf-dist/tex/latex/preprint/balance.sty\n"
        "some-package.name:\n"
        "  texmf-dist/doc/some-package.name/README\n"
    )
    assert setup_mod.parse_tlmgr_candidates(out) == ["preprint", "some-package.name"]


def test_render_fonts_tex_uses_static_paths_and_rejects_vf(setup_mod, tmp_path: Path) -> None:
    fonts = {
        "serif": tmp_path / "serif",
        "serif_bold": tmp_path / "serif_bold",
        "sans": tmp_path / "sans",
        "sans_bold": tmp_path / "sans_bold",
    }
    tex = setup_mod.render_fonts_tex(fonts)
    assert "fontset" not in tex
    assert "\\setCJKmainfont[" in tex and "Path=" in tex
    assert "-VF" not in tex

    bad = dict(fonts, serif=tmp_path / "NotoSerifCJK-VF.ttc")
    with pytest.raises(ValueError):
        setup_mod.render_fonts_tex(bad)


def test_discover_cjk_fonts_with_env_overrides_and_vf_guard(setup_mod, tmp_path: Path, monkeypatch) -> None:
    serif_dir = tmp_path / "serif"
    sans_dir = tmp_path / "sans"
    serif_dir.mkdir()
    sans_dir.mkdir()
    for name in ("NotoSerifCJK-Regular.ttc", "NotoSerifCJK-Bold.ttc", "NotoSerifCJK-VF.ttc"):
        (serif_dir / name).write_bytes(b"")
    for name in ("NotoSansCJK-Regular.ttc", "NotoSansCJK-Bold.ttc"):
        (sans_dir / name).write_bytes(b"")
    monkeypatch.setenv("BPZ_NOTO_SERIF_DIR", str(serif_dir))
    monkeypatch.setenv("BPZ_NOTO_SANS_DIR", str(sans_dir))
    fonts = setup_mod.discover_cjk_fonts()
    assert fonts["serif"] == (serif_dir / "NotoSerifCJK-Regular.ttc")
    assert "-VF" not in str(fonts["serif"])
    assert fonts["sans_bold"] == (sans_dir / "NotoSansCJK-Bold.ttc")


def test_verify_archive_sha256_rejects_mismatch(setup_mod, tmp_path: Path) -> None:
    archive = tmp_path / "tinytex.tar.xz"
    archive.write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        setup_mod.verify_archive_sha256(archive, "0" * 64)


def test_ensure_tex_env_is_idempotent_when_already_installed(setup_mod, tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    bin_dir = home / ".TinyTeX" / "bin" / "x86_64-linux"
    bin_dir.mkdir(parents=True)
    for name in ("xelatex", "kpsewhich", "tlmgr", "mktexlsr"):
        f = bin_dir / name
        f.write_text("#!/bin/sh\n", encoding="utf-8")
        f.chmod(0o755)

    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    (paper_dir / "main.tex").write_text("\\documentclass[a4paper,fleqn]{cas-dc}\n", encoding="utf-8")
    (tmp_path / "cas-dc.cls").write_text("% dummy cls", encoding="utf-8")

    serif_dir = tmp_path / "fonts_serif"
    sans_dir = tmp_path / "fonts_sans"
    serif_dir.mkdir()
    sans_dir.mkdir()
    for name in ("NotoSerifCJK-Regular.ttc", "NotoSerifCJK-Bold.ttc"):
        (serif_dir / name).write_bytes(b"")
    for name in ("NotoSansCJK-Regular.ttc", "NotoSansCJK-Bold.ttc"):
        (sans_dir / name).write_bytes(b"")
    monkeypatch.setenv("BPZ_NOTO_SERIF_DIR", str(serif_dir))
    monkeypatch.setenv("BPZ_NOTO_SANS_DIR", str(sans_dir))

    commands: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        commands.append(list(cmd))
        if cmd[0].endswith("kpsewhich") or cmd[0] == "kpsewhich":
            return subprocess.CompletedProcess(cmd, 0, stdout=str(tmp_path / "cas-dc.cls"), stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    result = setup_mod.ensure_tex_env(
        home=home, paper_dir=paper_dir, run_cmd=fake_run
    )
    assert result["xelatex"].endswith("xelatex")
    assert result["cas_dc_cls"]
    flat = [c for cmd in commands for c in cmd]
    assert "curl" not in flat and "tar" not in flat, "已存在可用 xelatex 与 cas-dc.cls 时不得重复下载/解压"
    fonts_file = paper_dir / "bpz-fonts.tex"
    assert fonts_file.exists() and "setCJKmainfont" in fonts_file.read_text(encoding="utf-8")


def test_resolve_missing_packages_installs_and_recovers(setup_mod, tmp_path: Path) -> None:
    attempts = {"compile": 0}
    installed: list[str] = []

    def fake_run(cmd, **kwargs):
        if cmd[0] == "xelatex":
            attempts["compile"] += 1
            if attempts["compile"] == 1:
                return subprocess.CompletedProcess(cmd, 1, stdout="! File `balance.sty' not found.", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="Output written on main.pdf (7 pages).", stderr="")
        if cmd[:3] == ["tlmgr", "search", "--global"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="preprint:\n  tex/latex/preprint/balance.sty\n", stderr="")
        if cmd[:2] == ["tlmgr", "install"]:
            installed.append(cmd[2])
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    env = setup_mod.resolve_missing_packages("xelatex", tmp_path, run_cmd=fake_run, max_iters=5)
    assert env["installed"] == ["preprint"]
    assert attempts["compile"] == 2


def test_build_paper_resolves_fallback_xelatex_and_counts_missing_chars(tmp_path: Path, monkeypatch) -> None:
    bp = _load("_build_paper_test", "scripts/build_paper.py")
    tiny = tmp_path / ".TinyTeX" / "bin" / "x86_64-linux"
    tiny.mkdir(parents=True)
    fake_xelatex = tiny / "xelatex"
    fake_xelatex.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_xelatex.chmod(0o755)

    monkeypatch.setattr("shutil.which", lambda name: None)
    resolved = bp.resolve_xelatex(home=tmp_path)
    assert resolved is not None and resolved.endswith("xelatex")

    # Simulate runner that writes a log with missing characters
    def fake_runner(cmd, **kwargs):
        log = tmp_path / "main.log"
        log.write_text("Missing character: There is no 中 (U+4E2D) in font!\nMissing character: x\nOutput written on main.pdf (7 pages).\n", encoding="utf-8")
        (tmp_path / "main.pdf").write_bytes(b"%PDF-1.5\n" + b"0" * 2000)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    pdf, pages, missing = bp.run_xelatex_passes(str(fake_xelatex), tmp_path, passes=2, runner=fake_runner)
    assert pdf.exists() and pages == "7" and missing == 2
