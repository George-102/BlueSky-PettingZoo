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


# ------------------------------------------------- 层次 bootstrap 与显著性表


def _per_seed_run(scenario: str, method: str, seed: int, values: list[float]) -> dict:
    return {
        "scenario": scenario,
        "method": method,
        "seed": seed,
        "metrics": {"episode_return": {"mean": sum(values) / len(values), "std": 0.0}},
        "per_seed": {"episode_return": values},
    }


def test_hierarchical_bootstrap_ci_is_reproducible_and_brackets_mean() -> None:
    s = _load_stats()
    runs = [
        _per_seed_run("crossing", "ippo", 0, [10.0, 12.0, 14.0]),
        _per_seed_run("crossing", "ippo", 1, [20.0, 22.0, 24.0]),
    ]
    first = s.hierarchical_bootstrap_ci(runs, "episode_return", seed=3, n_boot=500)  # type: ignore[attr-defined]
    second = s.hierarchical_bootstrap_ci(runs, "episode_return", seed=3, n_boot=500)  # type: ignore[attr-defined]
    assert first == second
    assert first["n_seeds"] == 2
    assert first["low"] <= first["point"] <= first["high"]
    assert first["point"] == pytest.approx(17.0)


def test_hierarchical_bootstrap_respects_seed_structure() -> None:
    """种子内取值差异大但种子间一致时，CI 不应把种子内噪声当独立样本放大。"""
    s = _load_stats()
    runs = [
        _per_seed_run("crossing", "ippo", 0, [0.0, 100.0]),
        _per_seed_run("crossing", "ippo", 1, [0.0, 100.0]),
    ]
    ci = s.hierarchical_bootstrap_ci(runs, "episode_return", seed=0, n_boot=400)  # type: ignore[attr-defined]
    assert ci["point"] == pytest.approx(50.0)
    assert ci["low"] <= 50.0 <= ci["high"]


def test_paired_method_differences_pairs_by_eval_seed() -> None:
    s = _load_stats()
    runs = [
        _per_seed_run("crossing", "ippo", 0, [10.0, 20.0]),
        _per_seed_run("crossing", "rule", 0, [4.0, 6.0]),
        _per_seed_run("crossing", "ippo", 1, [12.0, 22.0]),
        _per_seed_run("crossing", "rule", 1, [5.0, 7.0]),
    ]
    diffs = s.paired_method_differences(runs, "crossing", "episode_return", "ippo", "rule")  # type: ignore[attr-defined]
    assert diffs == [6.0, 14.0, 7.0, 15.0]


def test_build_significance_table_reports_holm_and_effect_size() -> None:
    s = _load_stats()
    runs = []
    for seed in range(3):
        runs.append(_per_seed_run("crossing", "ippo", seed, [10.0 + seed, 12.0 + seed]))
        runs.append(_per_seed_run("crossing", "rule", seed, [4.0, 5.0]))
    table = s.build_significance_table({"runs": runs}, ["episode_return"], n_boot=200)  # type: ignore[attr-defined]
    assert len(table["rows"]) == 1
    row = table["rows"][0]
    assert row["a"] == "ippo" and row["b"] == "rule"
    # 独立样本单位是训练种子（3 个），不能把 3×2 个评估 episode 当独立样本
    assert row["n_pairs"] == 3
    assert row["pairing_unit"] == "train_seed"
    # stage1: ippo=[11,12,13], rule=[4.5,4.5,4.5] → 配对差=[6.5,7.5,8.5]
    assert row["mean_diff"] == pytest.approx(7.5)
    assert row["p_holm"] >= row["p_raw"]
    assert row["cohens_dz"] > 0
    assert row["cliffs_delta"] == pytest.approx(1.0)
    assert row["metric_direction"] == "higher_better"
    assert row["favors"] == "a"
    assert row["direction_adjusted_mean_diff"] == pytest.approx(7.5)


def test_holm_adjust_matches_manual() -> None:
    s = _load_stats()
    out = s.holm_adjust([0.01, 0.04, 0.03])  # type: ignore[attr-defined]
    assert out[0] == pytest.approx(0.03)
    assert out[2] == pytest.approx(0.06)
    assert out[1] == pytest.approx(0.06)


def test_significance_direction_for_lower_better_metrics() -> None:
    s = _load_stats()
    runs = []
    for seed in range(3):
        runs.append(_per_seed_run("crossing", "m1", seed, [0.0, 0.2]))
        runs.append(_per_seed_run("crossing", "m2", seed, [1.0, 1.2]))
    rows = runs
    for r in rows:
        r["per_seed"]["collision_count"] = r["per_seed"]["episode_return"]
        r["metrics"]["collision_count"] = r["metrics"]["episode_return"]
    table = s.build_significance_table({"runs": rows}, ["collision_count"], n_boot=200)  # type: ignore[attr-defined]
    row = table["rows"][0]
    assert row["a"] == "m1" and row["b"] == "m2"
    assert row["metric_direction"] == "lower_better"
    assert row["mean_diff"] < 0
    assert row["direction_adjusted_mean_diff"] > 0
    assert row["favors"] == "a"
    assert table["n_train_seeds_max"] == 3


def test_verify_consistency_strict_detects_missing_rows(tmp_path: Path) -> None:
    s = _load_stats()
    import json

    result = {
        "runs": [
            _per_seed_run("crossing", "ippo", 0, [10.0, 12.0]),
            _per_seed_run("crossing", "ippo", 1, [20.0, 22.0]),
        ]
    }
    table = s.build_table(result, ["episode_return"])  # type: ignore[attr-defined]
    rp = tmp_path / "r.json"
    tp = tmp_path / "t.json"
    rp.write_text(json.dumps(result), encoding="utf-8")
    tp.write_text(json.dumps(table), encoding="utf-8")
    assert s.verify_consistency(rp, tp, strict=True)["ok"] is True  # type: ignore[attr-defined]
    # 删除一行后：非 strict 兼容部分表，strict 拒绝
    tp.write_text(json.dumps({"rows": table["rows"][:0]}), encoding="utf-8")
    s.verify_consistency(rp, tp)  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="行集合"):
        s.verify_consistency(rp, tp, strict=True)  # type: ignore[attr-defined]
