"""stats-003：图表严格生成、置信带、同步与同源清单测试。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_learning_curve_uses_fill_between_confidence_band(tmp_path: Path, monkeypatch) -> None:
    import matplotlib.axes

    e6 = _load("_e6_lc_test", "experiments/e6_figures.py")
    hist = [{"steps": (i + 1) * 100, "total_loss": 0.5 - 0.01 * i} for i in range(5)]
    runs = [
        {
            "scenario": sc,
            "method": me,
            "training_history": [dict(h, total_loss=h["total_loss"] + 0.05 * s) for h in hist],
        }
        for sc in ("crossing",)
        for me in ("ippo", "mappo")
        for s in range(3)
    ]
    monkeypatch.setattr(e6, "_load", lambda source: {"runs": runs})
    monkeypatch.setattr(e6, "FIG", tmp_path)
    bands: list[int] = []
    orig_fill = matplotlib.axes.Axes.fill_between

    def spy_fill(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        bands.append(1)
        return orig_fill(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "fill_between", spy_fill)
    e6.fig_learning_curve()
    assert len(bands) == 2, "每个（场景, 方法）组合都应绘制跨训练种子置信带"
    assert (tmp_path / "fig_learning_curve.png").stat().st_size > 1000


def test_fig_speedup_generated_from_results(tmp_path: Path) -> None:
    e6 = _load("_e6_sp_test", "experiments/e6_figures.py")
    e6.FIG = tmp_path
    e6.fig_speedup()
    out = tmp_path / "fig_speedup.png"
    assert out.exists() and out.stat().st_size > 1000


def test_e6_strict_mode_raises_when_source_missing(tmp_path: Path, monkeypatch) -> None:
    e6 = _load("_e6_strict_test", "experiments/e6_figures.py")
    empty_res = tmp_path / "empty_res"
    empty_res.mkdir()
    monkeypatch.setattr(e6, "RES", empty_res)
    monkeypatch.setattr(e6, "FIG", tmp_path / "out_figs")
    with pytest.raises(RuntimeError):
        e6.main(strict=True, expected=["fig_learning_curve_real.png"])


def test_generate_figures_syncs_and_builds_manifest(tmp_path: Path, monkeypatch) -> None:
    report = _load("_report_sync_test", "experiments/report.py")
    fig_dir = tmp_path / "figures"
    paper_fig_dir = tmp_path / "paper_figs"
    req = ("fig_a.png", "fig_b.png")

    def fake_gen(target_fig_dir: Path, expected: tuple[str, ...]) -> None:
        target_fig_dir.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(expected):
            (target_fig_dir / name).write_bytes(bytes(range(256)) * 6 + str(i).encode())

    monkeypatch.setattr(report, "_run_e6_strict", fake_gen)
    names = report.generate_figures(required=req, fig_dir=fig_dir, paper_fig_dir=paper_fig_dir)
    assert names == list(req)
    for name in req:
        a = (fig_dir / name).read_bytes()
        b = (paper_fig_dir / name).read_bytes()
        assert a == b, "同步到论文目录的图必须与生成目录逐字节一致"


def test_generate_figures_fails_if_any_required_missing(tmp_path: Path, monkeypatch) -> None:
    report = _load("_report_sync_fail", "experiments/report.py")
    req = ("fig_a.png", "fig_missing.png")

    def fake_gen(target_fig_dir: Path, expected: tuple[str, ...]) -> None:
        target_fig_dir.mkdir(parents=True, exist_ok=True)
        (target_fig_dir / "fig_a.png").write_bytes(bytes(range(256)) * 6)

    monkeypatch.setattr(report, "_run_e6_strict", fake_gen)
    with pytest.raises(RuntimeError, match="fig_missing.png"):
        report.generate_figures(required=req, fig_dir=tmp_path / "figs", paper_fig_dir=tmp_path / "pfigs")


def test_paper_build_fails_when_figure_generation_raises(tmp_path: Path, monkeypatch) -> None:
    bp = _load("_bp_test_figfail", "scripts/build_paper.py")
    # report.run 抛出 RuntimeError 时 build_paper 必须返回非零
    real = ROOT / "results" / "e4_real.json"
    if not real.exists():
        pytest.skip("e4_real.json 不存在")
    fake_report = type("R", (), {"run": staticmethod(lambda *a, **k: (_ for _ in ()).throw(RuntimeError("figure boom")))})
    real_load = bp._load_module
    monkeypatch.setattr(bp, "_load_module", lambda name, path: fake_report if name == "_bpz_report" else real_load(name, path))
    monkeypatch.setattr(bp, "resolve_xelatex", lambda home=None: str(tmp_path / "fake_xelatex"))
    monkeypatch.setattr(bp, "_ensure_fonts", lambda: None)
    assert bp.main() != 0
