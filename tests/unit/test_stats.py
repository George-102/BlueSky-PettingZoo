"""统计检验与汇总报表（stats-001）。TDD：先红后实现。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_stats() -> object:
    path = ROOT / "experiments" / "stats.py"
    spec = importlib.util.spec_from_file_location("_exp_stats", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ 两级聚合


def test_two_level_aggregate_run_level() -> None:
    """两级聚合：run 级标量跨训练种子聚合，不把 episode 当独立样本。"""
    s = _load_stats()
    runs = [
        {"metrics": {"episode_return": {"mean": 10.0, "std": 2.0}}},
        {"metrics": {"episode_return": {"mean": 20.0, "std": 3.0}}},
        {"metrics": {"episode_return": {"mean": 30.0, "std": 4.0}}},
    ]
    agg = s.aggregate_runs(runs, "episode_return")  # type: ignore[attr-defined]
    assert agg["mean"] == pytest.approx(20.0)
    assert agg["std"] == pytest.approx(10.0)
    assert agg["min"] == pytest.approx(10.0)
    assert agg["max"] == pytest.approx(30.0)
    assert agg["n"] == 3


def test_two_level_aggregate_prefers_inner_mean() -> None:
    """每个训练种子内先对评估种子取均值，再跨训练种子聚合。"""
    s = _load_stats()
    # per_seed 存在时，先按训练种子内 eval 种子取均值
    runs = [
        {"per_seed": {"episode_return": [8.0, 12.0]}, "metrics": {"episode_return": {"mean": 999.0}}},
        {"per_seed": {"episode_return": [18.0, 22.0]}, "metrics": {"episode_return": {"mean": 999.0}}},
    ]
    agg = s.aggregate_runs(runs, "episode_return")  # type: ignore[attr-defined]
    # 种子内: (8+12)/2=10, (18+22)/2=20；跨训练种子: (10+20)/2=15，非 999
    assert agg["mean"] == pytest.approx(15.0)
    assert agg["pairing_unit"] == "eval_seed"


def test_aggregate_missing_metric_raises() -> None:
    s = _load_stats()
    with pytest.raises(ValueError, match="episode_return"):
        s.aggregate_runs([{"metrics": {}}], "episode_return")  # type: ignore[attr-defined]


# ------------------------------------------------------------------ bootstrap CI


def test_paired_bootstrap_ci_reproducible() -> None:
    s = _load_stats()
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [0.0, 1.0, 2.0, 3.0, 4.0]
    ci1 = s.paired_bootstrap_ci(a, b, seed=42, n_boot=500)  # type: ignore[attr-defined]
    ci2 = s.paired_bootstrap_ci(a, b, seed=42, n_boot=500)  # type: ignore[attr-defined]
    assert ci1 == ci2
    assert ci1["point"] == pytest.approx(1.0)
    assert ci1["low"] <= ci1["point"] <= ci1["high"]
    assert ci1["n"] == 5


def test_bootstrap_ci_length_mismatch_rejected() -> None:
    s = _load_stats()
    with pytest.raises(ValueError, match="长度"):
        s.paired_bootstrap_ci([1, 2], [1], seed=0)  # type: ignore[attr-defined]


# ------------------------------------------------------------------ 检验与效应量


def test_wilcoxon_holm_correction() -> None:
    s = _load_stats()
    pairs = {
        ("a", "b"): ([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0, 6.0]),
        ("a", "c"): ([1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]),
    }
    out = s.wilcoxon_holm(pairs)  # type: ignore[attr-defined]
    assert len(out) == 2
    for row in out:
        assert 0.0 <= row["p_raw"] <= 1.0
        assert row["p_holm"] >= row["p_raw"]  # Holm 校正只增不减
        assert isinstance(row["significant"], bool)


def test_effect_size_direction() -> None:
    s = _load_stats()
    es = s.effect_size([3.0, 4.0, 5.0], [1.0, 2.0, 3.0])  # type: ignore[attr-defined]
    assert es["mean_diff"] == pytest.approx(2.0)
    assert es["cliffs_delta"] > 0  # a 整体大于 b
    es2 = s.effect_size([1.0, 2.0, 3.0], [3.0, 4.0, 5.0])  # type: ignore[attr-defined]
    assert es2["cliffs_delta"] < 0


# ------------------------------------------------------------------ 一致性校验


def test_verify_consistency_valid(tmp_path: Path) -> None:
    s = _load_stats()
    result = {
        "config": {"name": "x"},
        "runs": [
            {"scenario": "crossing", "method": "ippo", "seed": 0,
             "metrics": {"episode_return": {"mean": 10.0, "std": 2.0}}},
            {"scenario": "crossing", "method": "ippo", "seed": 1,
             "metrics": {"episode_return": {"mean": 20.0, "std": 2.0}}},
        ],
    }
    rp = tmp_path / "r.json"
    tp = tmp_path / "t.json"
    rp.write_text(__import__("json").dumps(result), encoding="utf-8")
    tp.write_text(__import__("json").dumps({"rows": [{
        "scenario": "crossing", "method": "ippo", "metric": "episode_return",
        "mean": 15.0, "std": 7.0710678118654755, "n": 2,
    }]}), encoding="utf-8")
    report = s.verify_consistency(rp, tp)  # type: ignore[attr-defined]
    assert report["ok"] is True


def test_verify_consistency_detects_mismatch(tmp_path: Path) -> None:
    s = _load_stats()
    import json

    result = {
        "config": {"name": "x"},
        "runs": [{"scenario": "c", "method": "ippo", "seed": 0,
                  "metrics": {"episode_return": {"mean": 10.0, "std": 2.0}}}],
    }
    (tmp_path / "r.json").write_text(json.dumps(result), encoding="utf-8")
    (tmp_path / "t.json").write_text(json.dumps({"rows": [{
        "scenario": "c", "method": "ippo", "metric": "episode_return",
        "mean": 999.0, "std": 2.0, "n": 1,
    }]}), encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        s.verify_consistency(tmp_path / "r.json", tmp_path / "t.json")  # type: ignore[attr-defined]
