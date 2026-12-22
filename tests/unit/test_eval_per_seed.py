"""逐评估种子指标回填（stats-001 前置）。TDD：先红后实现。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from bluesky_pettingzoo.core.types import EpisodeRecord

ROOT = Path(__file__).resolve().parents[2]


def _load_module() -> object:
    path = ROOT / "experiments" / "backfill_eval_per_seed.py"
    spec = importlib.util.spec_from_file_location("_exp_backfill_per_seed", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(seed: int, metrics: dict[str, float]) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=seed,
        seed=seed,
        scenario_fingerprint="fp",
        steps=10,
        metrics=metrics,
        action_log=[],
    )


def test_per_seed_metrics_follows_seed_order() -> None:
    m = _load_module()
    records = [
        _record(7, {"episode_return": 7.0}),
        _record(3, {"episode_return": 3.0}),
    ]
    per_seed = m.per_seed_metrics(records, [3, 7])  # type: ignore[attr-defined]
    assert per_seed["episode_return"] == [3.0, 7.0]


def test_per_seed_metrics_skips_incomplete_and_unstable() -> None:
    m = _load_module()
    records = [
        _record(0, {"episode_return": 1.0, "wall_time": 0.5, "env_steps_per_sec": 10.0}),
        _record(1, {"episode_return": 2.0}),
    ]
    per_seed = m.per_seed_metrics(records, [0, 1])  # type: ignore[attr-defined]
    assert "wall_time" not in per_seed
    assert "env_steps_per_sec" not in per_seed
    # 指标在部分种子上缺失时不写入，避免长度不一致的列
    assert per_seed["episode_return"] == [1.0, 2.0]


def test_aggregate_metrics_matches_mean_and_std() -> None:
    m = _load_module()
    agg = m.aggregate_metrics({"episode_return": [1.0, 2.0, 3.0]})  # type: ignore[attr-defined]
    assert agg["episode_return"]["mean"] == 2.0
    assert agg["episode_return"]["std"] > 0.0


def test_compare_metrics_detects_mismatch() -> None:
    m = _load_module()
    stored = {"episode_return": {"mean": 2.0, "std": 0.5}}
    recomputed = {"episode_return": {"mean": 2.5, "std": 0.5}}
    cmp = m.compare_metrics(stored, recomputed, 1e-6)  # type: ignore[attr-defined]
    assert cmp["mismatched"] == ["episode_return"]
    assert cmp["max_abs_diff"] == 0.5

    ok = m.compare_metrics(stored, recomputed, 1.0)  # type: ignore[attr-defined]
    assert ok["mismatched"] == []


def test_parser_requires_protocol() -> None:
    m = _load_module()
    parser = m.build_parser()  # type: ignore[attr-defined]
    args = parser.parse_args(["--protocol", "experiments/protocols/e4_real.yaml"])
    assert args.protocol.endswith("e4_real.yaml")
    assert args.dry_run is False
