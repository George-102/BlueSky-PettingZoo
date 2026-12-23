"""exp-012 真实引擎消融的汇总与校验测试。"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_module():
    spec = importlib.util.spec_from_file_location("_exp_e12_ablation", ROOT / "experiments" / "e12_ablation.py")
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _fake_run(seed: int, val: float) -> dict:
    return {
        "scenario": "crossing", "method": "ippo", "seed": seed,
        "metrics": {"episode_return": {"mean": val, "std": 1.0}},
        "per_seed": {"episode_return": [val - 1.0, val + 1.0], "task_completion_rate": [0.8, 0.6]},
    }


def test_two_level_stats_uses_train_seed_means() -> None:
    m = _load_module()
    runs = [_fake_run(0, 10.0), _fake_run(1, 20.0), _fake_run(2, 30.0)]
    st = m.two_level_stats(runs, "episode_return")
    assert st["run_means"] == pytest.approx([10.0, 20.0, 30.0])
    assert st["mean"] == pytest.approx(20.0)
    assert st["n_train_seeds"] == 3
    assert st["seeds"] == [0, 1, 2]


def test_paired_effect_bootstrap_reproducible_and_sign() -> None:
    m = _load_module()
    test = [12.0, 22.0, 31.0]
    ref = [10.0, 20.0, 30.0]
    a = m.paired_delta(test, ref, seed=7, n_boot=1000)
    b = m.paired_delta(test, ref, seed=7, n_boot=1000)
    assert a == b
    assert a["mean_delta"] == pytest.approx(1.6666666666666667)
    assert a["ci_low"] <= a["mean_delta"] <= a["ci_high"]
    assert a["pairing_unit"] == "train_seed"
    with pytest.raises(ValueError):
        m.paired_delta([1.0], [1.0, 2.0])


def test_validate_point_runs_rejects_bad_budget_hash_and_perseed(tmp_path: Path) -> None:
    m = _load_module()
    from bluesky_pettingzoo.config.protocol import load_protocol

    proto = load_protocol(ROOT / "experiments/protocols/exp012_lambda_0p5.yaml")
    payload = {"runs": []}
    problems = m.validate_point_runs(proto, payload, tmp_path)
    assert problems  # 缺 18 个 run

    # 构造完整但篡改一个 run 的 per_seed；done_steps 与 runner 口径一致（训练方法=预算，基线=0）
    runs = []
    for spec in proto.expand_runs():
        rd = spec.run_dir(tmp_path)
        rd.mkdir(parents=True)
        expected_steps = spec.train_steps if spec.method in ("ippo", "mappo", "mappo_norm") else 0
        (rd / "progress.json").write_text(
            __import__("json").dumps(
                {"status": "done", "done_steps": expected_steps, "protocol_sha256": proto.sha256()}
            ),
            encoding="utf-8",
        )
        per_seed = {k: [0.5] * 10 for k in m.ABLATION_METRICS}
        runs.append(
            {
                "scenario": spec.scenario, "method": spec.method, "seed": spec.seed,
                "metrics": {k: {"mean": 0.5, "std": 0.0} for k in m.ABLATION_METRICS},
                "per_seed": per_seed,
            }
        )
    good = {"runs": runs}
    assert m.validate_point_runs(proto, good, tmp_path) == []
    bad = copy.deepcopy(good)
    bad["runs"][0]["per_seed"]["episode_return"] = [0.5] * 3
    assert m.validate_point_runs(proto, bad, tmp_path)

    # 参考协议含 random/rule 基线：runner 对非训练方法 done_steps=0，训练方法=预算
    ref_proto = load_protocol(ROOT / "experiments/protocols/e4_real.yaml")
    ref_root = tmp_path / "ref"
    ref_runs = []
    baseline_spec = None
    for spec in ref_proto.expand_runs():
        rd = spec.run_dir(ref_root)
        rd.mkdir(parents=True)
        expected_steps = spec.train_steps if spec.method in ("ippo", "mappo", "mappo_norm") else 0
        (rd / "progress.json").write_text(
            __import__("json").dumps(
                {"status": "done", "done_steps": expected_steps, "protocol_sha256": ref_proto.sha256()}
            ),
            encoding="utf-8",
        )
        if spec.method in ("random", "rule") and baseline_spec is None:
            baseline_spec = spec
        per_seed = {k: [0.5] * len(ref_proto.eval_seeds) for k in m.ABLATION_METRICS}
        ref_runs.append(
            {
                "scenario": spec.scenario, "method": spec.method, "seed": spec.seed,
                "metrics": {k: {"mean": 0.5, "std": 0.0} for k in m.ABLATION_METRICS},
                "per_seed": per_seed,
            }
        )
    assert baseline_spec is not None
    assert m.validate_point_runs(ref_proto, {"runs": ref_runs}, ref_root) == []
    (baseline_spec.run_dir(ref_root) / "progress.json").write_text(
        __import__("json").dumps(
            {"status": "done", "done_steps": 1024, "protocol_sha256": ref_proto.sha256()}
        ),
        encoding="utf-8",
    )
    assert any("done_steps=" in p for p in m.validate_point_runs(ref_proto, {"runs": ref_runs}, ref_root))


def test_common_scenarios_methods_excludes_reference_only_baselines() -> None:
    m = _load_module()
    ref = [
        {"scenario": sc, "method": method, "seed": 0}
        for sc in ("crossing", "merging", "dense")
        for method in ("ippo", "mappo", "random", "rule")
    ]
    non_ref = [
        {"scenario": sc, "method": method, "seed": 0}
        for sc in ("crossing", "merging", "dense")
        for method in ("ippo", "mappo")
    ]
    data = {
        ("reward_lambda", 0.0, "real"): ref,
        ("reward_lambda", 0.0, "fake"): ref,
        ("reward_lambda", 0.5, "real"): non_ref,
        ("reward_lambda", 0.5, "fake"): non_ref,
    }
    common = m.common_scenarios_methods(data)
    assert common == sorted(
        (sc, method)
        for sc in ("crossing", "dense", "merging")
        for method in ("ippo", "mappo")
    )
    with pytest.raises(RuntimeError, match="无共同"):
        m.common_scenarios_methods({("reward_lambda", 0.0, "real"): [], ("reward_lambda", 0.5, "real"): non_ref})


def test_all_exp012_protocols_load_with_expected_overrides() -> None:
    from bluesky_pettingzoo.config.protocol import load_protocol

    for name, dim, val in [
        ("exp012_lambda_0p5", "reward", ("lambda", 0.5)),
        ("exp012_lambda_1p0", "reward", ("lambda", 1.0)),
        ("exp012_interval_1", "simulation", ("decision_interval", 1.0)),
        ("exp012_interval_10", "simulation", ("decision_interval", 10.0)),
    ]:
        for suffix, eng in (("", "bluesky"), ("_fake", "fake")):
            p = load_protocol(ROOT / f"experiments/protocols/{name}{suffix}.yaml")
            assert p.engine == eng
            assert p.methods == ("ippo", "mappo")
            assert p.train_steps_by_scenario == {"crossing": 16384, "merging": 32768, "dense": 16384}
            for s in p.scenarios:
                assert s.overrides[dim][val[0]] == val[1]
