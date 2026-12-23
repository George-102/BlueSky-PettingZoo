"""paper-002：LaTeX 数学字体编码修复（负号/乘号字形与 ToUnicode 映射）回归测试。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_bp():
    spec = importlib.util.spec_from_file_location("_bp_math_test", ROOT / "scripts" / "build_paper.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_pdf_math_text_accepts_proper_minus() -> None:
    bp = _load_bp()
    bp.check_pdf_math_text("完成率区间 (−0.375, −0.050)，回报 −262.76，5.89 × 10−9，普通文本 -16.27")


def test_check_pdf_math_text_rejects_asterisk_minus_corruption() -> None:
    bp = _load_bp()
    with pytest.raises(ValueError, match="负号字形映射异常"):
        bp.check_pdf_math_text("跨种子均值 *262.76 ± 9.60，负差 *0.2636")


def test_check_pdf_repro_hashes_accepts_full_and_rejects_clipped() -> None:
    bp = _load_bp()
    sha = "a" * 64
    manifest = {"protocols": [{"file": "smoke.yaml", "sha256": sha}]}
    bp.check_pdf_repro_hashes("表8\n" + sha[:32] + "\n" + sha[32:] + "\n", manifest)
    with pytest.raises(ValueError, match="SHA-256 不完整或被裁切"):
        bp.check_pdf_repro_hashes(sha[:32] + "\n" + sha[32:-5], manifest)


def test_paper_preamble_pins_unicode_math_and_package_dep() -> None:
    tex = (ROOT / "paper" / "cas-dc" / "main.tex").read_text(encoding="utf-8")
    assert r"\usepackage{unicode-math}" in tex
    assert r"\setmathfont{STIXMath-Regular.otf}" in tex

    spec = importlib.util.spec_from_file_location("_ste_test2", ROOT / "scripts" / "setup_tex_env.py")
    assert spec is not None and spec.loader is not None
    ste = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ste)
    assert "unicode-math" in ste.TLMGR_BASE_PACKAGES
