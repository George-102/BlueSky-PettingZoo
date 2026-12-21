"""MAPPO 集中式 Critic 状态归一化（marl-005）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.experiment import runner
from bluesky_pettingzoo.experiment.run_store import load_checkpoint, save_checkpoint
from bluesky_pettingzoo.marl.mappo import MAPPOTrainer
from bluesky_pettingzoo.marl.norm import RunningMeanStd


def _cfg() -> dict[str, Any]:
    return {
        "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
        "termination": {"los_tolerance": 100.0},
    }


def _make_trainer(*, norm: bool = False) -> tuple[BlueSkyParallelEnv, MAPPOTrainer]:
    env = BlueSkyParallelEnv(engine="fake", config=_cfg())
    trainer = MAPPOTrainer(
        env=env,
        hidden=[8, 8],
        epochs=1,
        minibatch_size=8,
        lr=0.001,
        seed=0,
        reward_scale=0.02,
        device="cpu",
        critic_state_norm=norm,
    )
    return env, trainer


def test_running_mean_std_updates_and_clips() -> None:
    rms = RunningMeanStd((3,), epsilon=1e-4, clip=10.0)
    rms.update(np.zeros((4, 3), dtype=np.float64))
    rms.update(np.full((2, 3), 100.0, dtype=np.float64))
    assert rms.count == pytest.approx(6.0 + 1e-4)
    normalized = rms.normalize(np.array([[100.0, 100.0, 100.0]], dtype=np.float64))
    assert np.isfinite(normalized).all()
    assert np.all(np.abs(normalized) <= 10.0)


def test_running_mean_std_state_dict_roundtrip() -> None:
    rms = RunningMeanStd((2,), epsilon=1e-4, clip=10.0)
    rms.update(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64))
    state = rms.state_dict()
    restored = RunningMeanStd((2,))
    restored.load_state_dict(state)
    np.testing.assert_array_equal(restored.mean, rms.mean)
    np.testing.assert_array_equal(restored.var, rms.var)
    assert restored.count == pytest.approx(rms.count)
    assert restored.clip == rms.clip


def test_state_norm_updates_only_during_training_collection() -> None:
    env, trainer = _make_trainer(norm=True)
    assert trainer.state_rms is not None
    try:
        trainer.collect(32, seed=1000)
        count_after_collect = trainer.state_rms.count
        assert count_after_collect > trainer.state_rms.epsilon

        obs, infos = env.reset(seed=2000)
        acting = list(env.agents)
        masks = {a: infos[a]["action_mask"] for a in acting}
        trainer.select_actions(obs, masks, acting, env.state(), deterministic=True)
        assert trainer.state_rms.count == count_after_collect
        trainer.act(obs[acting[0]], masks[acting[0]])
        assert trainer.state_rms.count == count_after_collect
    finally:
        env.close()


def test_norm_off_uses_raw_state_and_norm_on_uses_clipped_state() -> None:
    env_off, off = _make_trainer(norm=False)
    env_on, on = _make_trainer(norm=True)
    state = np.arange(off.state_dim, dtype=np.float32)
    try:
        assert off.state_rms is None
        raw = off._critic_state_tensor(state).cpu().numpy()
        np.testing.assert_array_equal(raw, state[None, :])

        assert on.state_rms is not None
        on.state_rms.update(np.full((3, on.state_dim), 100.0, dtype=np.float64))
        normalized = on._critic_state_tensor(state).cpu().numpy()
        assert np.isfinite(normalized).all()
        assert np.all(np.abs(normalized) <= on.state_norm_clip)
        assert not np.allclose(normalized, state[None, :])
    finally:
        env_off.close()
        env_on.close()


def test_checkpoint_restores_state_norm(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoint.pt"
    env, trainer = _make_trainer(norm=True)
    assert trainer.state_rms is not None
    try:
        trainer.collect(32, seed=1000)
        trainer.update(trainer.collect(32, seed=1001))
        save_checkpoint(trainer, ckpt, extra={"done_steps": 32})
        expected = trainer.state_rms.state_dict()

        trainer.state_rms.update(np.full((5, trainer.state_dim), -1000.0, dtype=np.float64))
        load_checkpoint(trainer, ckpt)
        np.testing.assert_array_equal(trainer.state_rms.mean, expected["mean"])
        np.testing.assert_array_equal(trainer.state_rms.var, expected["var"])
        assert trainer.state_rms.count == pytest.approx(expected["count"])
    finally:
        env.close()


def _protocol_dict() -> dict[str, Any]:
    return {
        "name": "unit_state_norm",
        "engine": "fake",
        "formal": False,
        "device": "cpu",
        "workers": 1,
        "out_root": "results",
        "scenarios": [{"name": "crossing", "n_aircraft": 2}],
        "methods": ["mappo_norm"],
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


def test_protocol_accepts_mappo_norm_and_runner_maps_to_normalized_mappo(
    tmp_path: Path,
) -> None:
    path = tmp_path / "proto.yaml"
    path.write_text(yaml.safe_dump(_protocol_dict(), allow_unicode=True, sort_keys=False), encoding="utf-8")
    proto = load_protocol(path)
    spec = proto.expand_runs()[0]
    assert spec.method == "mappo_norm"

    env = BlueSkyParallelEnv(engine="fake", config=runner.run_config(proto, spec))
    try:
        trainer = runner.build_trainer(spec.method, proto, env, "cpu", spec.seed)
        assert isinstance(trainer, MAPPOTrainer)
        assert trainer.critic_state_norm is True
        assert trainer.state_rms is not None
    finally:
        env.close()
