"""训练数值护栏与异常熔断（marl-006）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.experiment import runner
from bluesky_pettingzoo.experiment.run_store import ProgressRecord
from bluesky_pettingzoo.marl.guards import TrainingGuardError
from bluesky_pettingzoo.marl.ippo import IPPOTrainer


def _make_trainer() -> tuple[BlueSkyParallelEnv, IPPOTrainer]:
    cfg = {
        "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
        "termination": {"los_tolerance": 100.0},
    }
    env = BlueSkyParallelEnv(engine="fake", config=cfg)
    trainer = IPPOTrainer(
        env=env,
        hidden=[8, 8],
        epochs=1,
        minibatch_size=8,
        lr=0.001,
        seed=0,
        reward_scale=0.02,
        device="cpu",
    )
    return env, trainer


def test_nonfinite_advantages_abort_update(monkeypatch: pytest.MonkeyPatch) -> None:
    env, trainer = _make_trainer()

    def inject_nan(gamma: float, lam: float) -> None:
        return None

    try:
        buf = trainer.collect(32, seed=1000)
        monkeypatch.setattr(buf, "compute_gae", inject_nan)
        buf.advantages[: buf.ptr] = np.inf
        with pytest.raises(TrainingGuardError, match="advantages"):
            trainer.update(buf)
    finally:
        env.close()


def test_nonfinite_total_loss_abort_update() -> None:
    env, trainer = _make_trainer()
    trainer.c_v = float("nan")
    try:
        buf = trainer.collect(32, seed=1000)
        with pytest.raises(TrainingGuardError, match="total_loss"):
            trainer.update(buf)
    finally:
        env.close()


def test_update_logs_grad_norm_before_and_after_clipping() -> None:
    env, trainer = _make_trainer()
    try:
        buf = trainer.collect(32, seed=1000)
        stats = trainer.update(buf)
        assert stats["grad_norm_before"] > 0
        assert stats["grad_norm_after"] <= trainer.max_grad_norm + 1e-6
        assert stats["grad_norm_after"] <= stats["grad_norm_before"] + 1e-6
    finally:
        env.close()


def test_update_logs_reward_scale_and_obs_out_of_range_count() -> None:
    env, trainer = _make_trainer()
    try:
        buf = trainer.collect(32, seed=1000)
        buf.obs_own[0, 0, 0] = 1e6
        stats = trainer.update(buf)
        assert stats["reward_scale"] == trainer.reward_scale
        assert stats["obs_out_of_range_count"] >= 1
        assert stats["obs_abs_max"] >= 1e6
        assert stats["reward_scaled_abs_max"] >= 0.0
    finally:
        env.close()


def _protocol_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": "unit_guard",
        "engine": "fake",
        "formal": False,
        "device": "cpu",
        "workers": 1,
        "out_root": "results",
        "scenarios": [{"name": "crossing", "n_aircraft": 2}],
        "methods": ["ippo"],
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


def _write_protocol(tmp_path: Path) -> Any:
    path = tmp_path / "proto.yaml"
    path.write_text(
        yaml.safe_dump(_protocol_dict(), allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return load_protocol(path)


def test_guard_failure_marks_run_failed_and_writes_scene(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proto = _write_protocol(tmp_path)
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "fused"

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise TrainingGuardError("total_loss", float("nan"), {"batch": 7})

    monkeypatch.setattr(runner, "run_training", boom)
    with pytest.raises(TrainingGuardError, match="total_loss"):
        runner.execute_run(proto, spec, run_dir=run_dir, log=None)

    prog = ProgressRecord.load(run_dir / "progress.json")
    assert prog is not None
    assert prog.status == "failed"
    assert "TrainingGuardError" in prog.error
    assert not (run_dir / "eval.json").exists()
    guard = json.loads((run_dir / "guard.json").read_text(encoding="utf-8"))
    assert guard["error"]["metric"] == "total_loss"
    assert guard["error"]["detail"]["batch"] == 7
    assert guard["run_key"] == spec.key()
    assert guard["protocol_sha256"] == proto.sha256()
    assert guard["history_tail"] == []


def test_failed_guard_run_is_retryable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proto = _write_protocol(tmp_path)
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "retry"

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise TrainingGuardError("returns", float("inf"), {})

    monkeypatch.setattr(runner, "run_training", boom)
    with pytest.raises(TrainingGuardError):
        runner.execute_run(proto, spec, run_dir=run_dir, log=None)
    monkeypatch.undo()

    result = runner.execute_run(proto, spec, run_dir=run_dir, resume=True, log=None)
    prog = ProgressRecord.load(run_dir / "progress.json")
    assert prog is not None
    assert prog.status == "done"
    assert prog.attempts == 2
    assert prog.error == ""
    assert len(result["training_history"]) == 3
