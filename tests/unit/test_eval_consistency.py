"""训练/评估路径一致性（marl-007）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.experiment import runner
from bluesky_pettingzoo.experiment.run_store import ProgressRecord
from bluesky_pettingzoo.marl import ppo as ppo_module
from bluesky_pettingzoo.marl.ippo import IPPOTrainer
from bluesky_pettingzoo.marl.mappo import MAPPOTrainer


def _protocol_dict(method: str = "ippo", **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": "unit_eval_consistency",
        "engine": "fake",
        "formal": False,
        "device": "cpu",
        "workers": 1,
        "out_root": "results",
        "scenarios": [{"name": "crossing", "n_aircraft": 2}],
        "methods": [method],
        "train_seeds": [0],
        "eval_seeds": [10, 11],
        "train_seed_offset": 1000,
        "train_steps_by_scenario": {"crossing": 96},
        "rollout_steps": 32,
        "trainer": {
            "hidden": [8, 8],
            "epochs": 1,
            "minibatch_size": 8,
            "lr": 0.001,
            "reward_scale": 0.02,
        },
    }
    data.update(overrides)
    return data


def _write_protocol(tmp_path: Path, method: str = "ippo") -> Any:
    path = tmp_path / "proto.yaml"
    path.write_text(
        yaml.safe_dump(_protocol_dict(method), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return load_protocol(path)


def test_deterministic_act_matches_training_mask_semantics() -> None:
    cfg = {
        "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
        "termination": {"los_tolerance": 100.0},
    }
    env = BlueSkyParallelEnv(engine="fake", config=cfg)
    trainer = IPPOTrainer(
        env=env, hidden=[8, 8], epochs=1, minibatch_size=8, lr=0.001, seed=0, device="cpu"
    )
    try:
        obs, infos = env.reset(seed=10)
        acting = list(env.agents)
        masks = {a: infos[a]["action_mask"] for a in acting}
        batch_actions, _, _ = trainer.select_actions(
            obs, masks, acting, env.state(), deterministic=True
        )
        for i, agent in enumerate(acting):
            single = trainer.act(obs[agent], masks[agent])
            assert single.tolist() == batch_actions[i].tolist()
    finally:
        env.close()


def test_evaluate_does_not_update_state_norm(tmp_path: Path) -> None:
    proto = _write_protocol(tmp_path, method="mappo_norm")
    spec = proto.expand_runs()[0]
    env = BlueSkyParallelEnv(engine="fake", config=runner.run_config(proto, spec))
    trainer = runner.build_trainer(spec.method, proto, env, "cpu", spec.seed)
    assert isinstance(trainer, MAPPOTrainer)
    assert trainer.state_rms is not None
    try:
        trainer.collect(32, seed=1000)
        count = trainer.state_rms.count
        trainer.evaluate(env=env, seeds=[10], engine="fake")
        assert trainer.state_rms.count == count
    finally:
        env.close()


def test_final_checkpoint_is_saved_when_checkpoint_every_zero(tmp_path: Path) -> None:
    proto = _write_protocol(tmp_path)
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "final_ckpt"
    result = runner.execute_run(proto, spec, run_dir=run_dir, checkpoint_every=0, log=None)
    assert (run_dir / "checkpoint.pt").exists()
    prog = ProgressRecord.load(run_dir / "progress.json")
    assert prog is not None and prog.status == "done"
    assert len(result["training_history"]) == 3


def test_runner_reloads_final_checkpoint_before_eval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proto = _write_protocol(tmp_path)
    spec = proto.expand_runs()[0]
    real_load = runner.load_checkpoint
    calls: list[str] = []

    def spy_load(trainer: Any, path: Any) -> Any:
        calls.append(str(path))
        return real_load(trainer, path)

    monkeypatch.setattr(runner, "load_checkpoint", spy_load)
    runner.execute_run(proto, spec, run_dir=tmp_path / "reload", checkpoint_every=0, log=None)
    assert len(calls) == 1


def test_evaluate_checkpoint_twice_is_identical(tmp_path: Path) -> None:
    proto = _write_protocol(tmp_path, method="mappo_norm")
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "eval_twice"
    runner.execute_run(proto, spec, run_dir=run_dir, checkpoint_every=0, log=None)

    first = runner.evaluate_checkpoint(proto, spec, run_dir / "checkpoint.pt", device="cpu")
    second = runner.evaluate_checkpoint(proto, spec, run_dir / "checkpoint.pt", device="cpu")
    for key in runner.SUMMARY_KEYS:
        if key == "env_steps_per_sec":
            continue
        assert first["aggregate"][key]["mean"] == pytest.approx(
            second["aggregate"][key]["mean"], rel=1e-9, abs=1e-12
        )


def test_evaluate_uses_protocol_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    class FakeEvaluator:
        def __init__(self, config: Any, engine: str, seeds: list[int]) -> None:
            seen["engine"] = engine
            seen["seeds"] = seeds

        def run(self, env: Any = None, policy: Any = None) -> list[Any]:
            return []

        def aggregate(self, records: list[Any]) -> dict[str, Any]:
            return {}

    monkeypatch.setattr(ppo_module, "Evaluator", FakeEvaluator)
    proto = _write_protocol(tmp_path)
    spec = proto.expand_runs()[0]
    env = BlueSkyParallelEnv(engine="fake", config=runner.run_config(proto, spec))
    trainer = runner.build_trainer(spec.method, proto, env, "cpu", spec.seed)
    try:
        trainer.evaluate(env=env, seeds=[10], engine="bluesky")
        assert seen["engine"] == "bluesky"
        assert seen["seeds"] == [10]
    finally:
        env.close()


def test_compare_eval_devices_supports_single_device(tmp_path: Path) -> None:
    proto = _write_protocol(tmp_path, method="mappo_norm")
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "single_device"
    runner.execute_run(proto, spec, run_dir=run_dir, checkpoint_every=0, log=None)
    report = runner.compare_eval_devices(
        proto, spec, run_dir / "checkpoint.pt", devices=("cpu",), tolerance=1e-4
    )
    assert report["within_tolerance"] is True
    assert report["max_abs_diff"] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA 不可用")
def test_cpu_cuda_eval_consistency_within_tolerance(tmp_path: Path) -> None:
    proto = _write_protocol(tmp_path, method="mappo_norm")
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "device_compare"
    runner.execute_run(proto, spec, run_dir=run_dir, checkpoint_every=0, log=None)
    report = runner.compare_eval_devices(
        proto, spec, run_dir / "checkpoint.pt", devices=("cpu", "cuda"), tolerance=1e-4
    )
    assert report["within_tolerance"] is True
    assert report["max_abs_diff"] <= 1e-4
