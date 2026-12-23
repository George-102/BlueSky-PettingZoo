"""E8-c sim-to-real 迁移对比（exp-011）纯函数测试。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from bluesky_pettingzoo.experiment.eval_perseed import relative_gap

ROOT = Path(__file__).resolve().parents[2]


def _load_module() -> object:
    path = ROOT / "experiments" / "e8c_sim2real.py"
    spec = importlib.util.spec_from_file_location("_exp_e8c_sim2real", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paired_bootstrap_ci_is_reproducible() -> None:
    m = _load_module()
    a = [1.0, 2.0, 3.0, 4.0]
    b = [0.5, 1.5, 2.5, 3.5]
    first = m.paired_bootstrap_ci(a, b, seed=7, n_boot=500)  # type: ignore[attr-defined]
    second = m.paired_bootstrap_ci(a, b, seed=7, n_boot=500)  # type: ignore[attr-defined]
    assert first == second
    assert first["point"] > 0.0
    assert first["low"] <= first["point"] <= first["high"]
    assert first["n"] == 4


def test_paired_bootstrap_ci_rejects_length_mismatch() -> None:
    import pytest

    m = _load_module()
    with pytest.raises(ValueError):
        m.paired_bootstrap_ci([1.0], [1.0, 2.0])  # type: ignore[attr-defined]


def test_aggregate_by_group_is_two_level() -> None:
    m = _load_module()
    runs = [
        {"metrics": {"episode_return": {"abs_gap": -2.0, "rel_gap": -0.1, "sim_trained_mean": 8.0, "real_trained_mean": 10.0}}},
        {"metrics": {"episode_return": {"abs_gap": 0.0, "rel_gap": 0.0, "sim_trained_mean": 10.0, "real_trained_mean": 10.0}}},
        {"metrics": {"episode_return": {"abs_gap": 2.0, "rel_gap": 0.1, "sim_trained_mean": 12.0, "real_trained_mean": 10.0}}},
    ]
    agg = m.aggregate_by_group(runs, "episode_return")  # type: ignore[attr-defined]
    assert agg["n_seeds"] == 3
    assert agg["abs_gap_mean"] == 0.0
    assert agg["abs_gap_min"] == -2.0
    assert agg["abs_gap_max"] == 2.0
    assert agg["pairing_unit"] == "train_seed"


def test_relative_gap_uses_real_as_baseline() -> None:
    assert relative_gap([10.0, 10.0], [20.0, 20.0]) == -0.5
    assert relative_gap([10.0], [0.0]) == 0.0


def _synthetic_summary() -> dict:

    metric_names = ["episode_return", "task_completion_rate", "collision_count", "los_count", "conflict_rate", "avg_flight_time", "min_separation_h"]
    runs = []
    for scenario in ("crossing", "merging"):
        for method in ("ippo", "mappo"):
            for seed in range(3):
                metrics = {}
                for name in metric_names:
                    sim_v = 0.8 + 0.05 * seed
                    real_v = 0.6
                    metrics[name] = {
                        "sim_trained_mean": sim_v,
                        "real_trained_mean": real_v,
                        "abs_gap": sim_v - real_v,
                        "rel_gap": (sim_v - real_v) / real_v,
                    }
                runs.append(
                    {
                        "scenario": scenario,
                        "method": method,
                        "seed": seed,
                        "status": "ok",
                        "metrics": metrics,
                    }
                )
    return {"runs": runs, "groups": {}}


def test_aggregate_by_group_includes_bootstrap_ci_and_stage1_means() -> None:
    m = _load_module()
    runs = _synthetic_summary()["runs"][:3]
    agg = m.aggregate_by_group(runs, "task_completion_rate")  # type: ignore[attr-defined]
    assert agg["pairing_unit"] == "train_seed"
    assert agg["n_seeds"] == 3
    assert abs(agg["sim_trained_mean"] - 0.85) < 1e-9
    assert abs(agg["real_trained_mean"] - 0.6) < 1e-9
    for key in ("abs_gap_ci", "rel_gap_ci"):
        ci = agg[key]
        assert ci["low"] <= ci["point"] <= ci["high"]
        assert ci["n"] == 3 and ci["pairing_unit"] == "train_seed"
        assert ci["low"] < ci["high"], "非退化样本不应产生零宽伪 CI"
    again = m.aggregate_by_group(runs, "task_completion_rate")  # type: ignore[attr-defined]
    assert again == agg, "bootstrap CI 必须固定种子可复现"


def test_reaggregate_summary_rebuilds_groups_without_rerunning_sims() -> None:
    m = _load_module()
    summary = _synthetic_summary()
    first = m.reaggregate_summary(summary)  # type: ignore[attr-defined]
    assert len(first["groups"]) == 4
    assert "task_completion_rate" in first["groups"]["crossing/ippo"]
    assert first["groups"] == m.reaggregate_summary(summary)["groups"]  # type: ignore[attr-defined]


def test_write_gap_csv_matches_groups(tmp_path: Path) -> None:
    import csv

    m = _load_module()
    summary = m.reaggregate_summary(_synthetic_summary())  # type: ignore[attr-defined]
    summary["real_protocol_sha256"] = "abc"
    summary["fake_protocol_sha256"] = "def"
    out = tmp_path / "e8c.csv"
    m.write_gap_csv(summary, out)  # type: ignore[attr-defined]
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 4 * len(m.REPORT_METRICS)  # type: ignore[attr-defined]
    entry = summary["groups"]["crossing/ippo"]["task_completion_rate"]
    row = next(
        r for r in rows if r["group"] == "crossing/ippo" and r["metric"] == "task_completion_rate"
    )
    assert float(row["abs_gap_mean"]) == float(f"{entry['abs_gap_mean']:.6f}")
    assert float(row["abs_gap_ci_low"]) == float(f"{entry['abs_gap_ci']['low']:.6f}")
    assert float(row["abs_gap_ci_high"]) == float(f"{entry['abs_gap_ci']['high']:.6f}")


def test_fig_sim2real_gap_uses_real_ci_errorbars(monkeypatch, tmp_path: Path) -> None:
    import importlib.util

    import matplotlib.axes

    path = ROOT / "experiments" / "e6_figures.py"
    spec = importlib.util.spec_from_file_location("_e6_fig_test", path)
    assert spec is not None and spec.loader is not None
    fig_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig_mod)

    groups = {
        "crossing/ippo": {
            "task_completion_rate": {
                "abs_gap_mean": 0.1,
                "rel_gap_mean": 0.2,
                "abs_gap_ci": {"point": 0.1, "low": 0.02, "high": 0.18, "n": 3},
                "rel_gap_ci": {"point": 0.2, "low": 0.04, "high": 0.36, "n": 3},
            }
        }
    }
    monkeypatch.setattr(fig_mod, "_load", lambda name: {"groups": groups})
    monkeypatch.setattr(fig_mod, "FIG", tmp_path)
    captured: dict[str, object] = {}
    orig_errorbar = matplotlib.axes.Axes.errorbar

    def spy_errorbar(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        captured["yerr"] = kwargs.get("yerr")
        return orig_errorbar(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "errorbar", spy_errorbar)
    fig_mod.fig_sim2real_gap(metric="task_completion_rate")
    yerr = captured.get("yerr")
    assert yerr is not None, "fig_sim2real_gap 必须绘制真实 95% CI 误差棒"
    # yerr 形状为 [lower, upper]：lower = value - low, upper = high - value
    assert abs(float(yerr[0][0]) - 0.08) < 1e-6  # type: ignore[index]
    assert abs(float(yerr[1][0]) - 0.08) < 1e-6  # type: ignore[index]
    assert (tmp_path / "fig_sim2real_gap.png").stat().st_size > 1000
