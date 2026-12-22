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
        {"metrics": {"episode_return": {"abs_gap": -2.0, "rel_gap": -0.1}}},
        {"metrics": {"episode_return": {"abs_gap": 0.0, "rel_gap": 0.0}}},
        {"metrics": {"episode_return": {"abs_gap": 2.0, "rel_gap": 0.1}}},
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
