"""轨迹级多进程采样（train-004）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.marl import trajectory_sampler as ts
from bluesky_pettingzoo.marl.ippo import IPPOTrainer

CFG = {
    "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
    "termination": {"los_tolerance": 100.0},
}


def _make_trainer() -> tuple[BlueSkyParallelEnv, IPPOTrainer]:
    env = BlueSkyParallelEnv(engine="fake", config=CFG)
    trainer = IPPOTrainer(
        env=env,
        hidden=[16, 16],
        epochs=1,
        minibatch_size=8,
        lr=0.001,
        seed=0,
        reward_scale=0.02,
        device="cpu",
    )
    return env, trainer


def test_collect_can_keep_state_norm_frozen() -> None:
    env, trainer = _make_trainer()
    try:
        trainer.collect(32, seed=1000, update_state_rms=False)
        assert trainer.state_rms is None  # IPPO 无集中式状态归一化
    finally:
        env.close()


def test_worker_chunk_has_required_fields_and_dtypes() -> None:
    env, trainer = _make_trainer()
    try:
        task = ts.build_task(trainer, steps=16, seed=1000)
        chunk = ts._collect_chunk(task)
        n_agents = len(trainer.env.possible_agents)
        assert chunk["steps"] == 16
        assert chunk["obs_own"].shape == (16, n_agents, 13)
        assert chunk["obs_neighbors"].shape == (16, n_agents, trainer.k, 11)
        assert chunk["obs_neighbor_mask"].shape == (16, n_agents, trainer.k)
        assert chunk["state"].shape == (16, trainer.state_dim)
        assert chunk["actions"].shape == (16, n_agents, 3)
        assert chunk["logp"].shape == (16, n_agents)
        assert chunk["values"].shape == (16, n_agents)
        assert chunk["bootstrap_values"].shape == (16, n_agents)
        assert chunk["rewards"].shape == (16, n_agents)
        assert chunk["terminations"].shape == (16, n_agents)
        assert chunk["truncations"].shape == (16, n_agents)
        assert chunk["valid"].shape == (16, n_agents)
        assert chunk["obs_own"].dtype == np.float32
        assert chunk["actions"].dtype == np.int64
        assert chunk["terminations"].dtype == np.bool_
        assert chunk["valid"].dtype == np.bool_
    finally:
        env.close()


def test_worker_actions_are_sampled_not_argmax() -> None:
    env, trainer = _make_trainer()
    try:
        with __import__("torch").no_grad():
            for head in (
                trainer.actor.head_hdg,
                trainer.actor.head_spd,
                trainer.actor.head_vs,
            ):
                head.bias.zero_()
        task = ts.build_task(trainer, steps=16, seed=1000)
        sampled = ts._collect_chunk(task)["actions"]

        env2, deterministic_trainer = _make_trainer()
        try:
            with __import__("torch").no_grad():
                for head in (
                    deterministic_trainer.actor.head_hdg,
                    deterministic_trainer.actor.head_spd,
                    deterministic_trainer.actor.head_vs,
                ):
                    head.bias.zero_()
            obs, infos = env2.reset(seed=1000)
            expected: list[np.ndarray] = []
            for _ in range(16):
                acting = list(env2.agents)
                if not acting:
                    break
                masks = {a: infos[a]["action_mask"] for a in acting}
                acts, _, _ = deterministic_trainer.select_actions(
                    obs, masks, acting, env2.state(), deterministic=True
                )
                expected.append(acts)
                action_dict = {a: acts[i] for i, a in enumerate(acting)}
                obs, _, _, _, infos = env2.step(action_dict)
            deterministic = np.stack(expected)
            assert not np.array_equal(sampled[: len(expected)], deterministic)
        finally:
            env2.close()
    finally:
        env.close()


def test_one_worker_matches_sequential_chunk() -> None:
    env, trainer = _make_trainer()
    try:
        task = ts.build_task(trainer, steps=32, seed=1000)
        direct = ts._collect_chunk(task)
        sampler = ts.TrajectorySampler.from_trainer(trainer, n_workers=1)
        buffer = sampler.collect(trainer, steps=32, seed=1000)
        np.testing.assert_array_equal(buffer.obs_own, direct["obs_own"])
        np.testing.assert_array_equal(buffer.actions, direct["actions"])
        np.testing.assert_array_equal(buffer.bootstrap_values, direct["bootstrap_values"])
    finally:
        env.close()


def test_bootstrap_and_gae_match_single_process_chunk() -> None:
    env, trainer = _make_trainer()
    try:
        chunk1 = ts._collect_chunk(ts.build_task(trainer, steps=16, seed=1000))
        chunk2 = ts._collect_chunk(ts.build_task(trainer, steps=16, seed=1001))
        merged = ts.merge_chunks([chunk1, chunk2], len(env.possible_agents), trainer.k, trainer.state_dim)
        single = ts.merge_chunks([chunk1], len(env.possible_agents), trainer.k, trainer.state_dim)
        merged.compute_gae(trainer.gamma, trainer.lam)
        single.compute_gae(trainer.gamma, trainer.lam)
        np.testing.assert_allclose(
            merged.advantages[:16], single.advantages[:16], rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(merged.returns[:16], single.returns[:16], rtol=1e-6, atol=1e-6)
    finally:
        env.close()


def test_multi_worker_returns_full_buffer() -> None:
    env, trainer = _make_trainer()
    try:
        sampler = ts.TrajectorySampler.from_trainer(trainer, n_workers=2)
        buffer = sampler.collect(trainer, steps=32, seed=1000)
        assert buffer.ptr == 32
        assert buffer.obs_own.shape == (32, len(env.possible_agents), 13)
        assert sampler.last_stats["n_workers"] == 2
        assert sampler.last_stats["steps_per_sec"] > 0
    finally:
        env.close()


def test_worker_failure_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    env, trainer = _make_trainer()
    calls = {"n": 0}
    real = ts._collect_chunk

    def flaky(task: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("worker crashed")
        return real(task)

    try:
        monkeypatch.setattr(ts, "_collect_chunk", flaky)
        sampler = ts.TrajectorySampler.from_trainer(trainer, n_workers=1, max_retries=1)
        buffer = sampler.collect(trainer, steps=16, seed=1000)
        assert buffer.ptr == 16
        assert calls["n"] == 2
    finally:
        env.close()


def test_protocol_accepts_sampler_workers(tmp_path: Path) -> None:
    data: dict[str, Any] = {
        "name": "unit_sampler",
        "engine": "fake",
        "formal": False,
        "device": "cpu",
        "workers": 1,
        "sampler_workers": 2,
        "out_root": "results",
        "scenarios": [{"name": "crossing", "n_aircraft": 2}],
        "methods": ["ippo"],
        "train_seeds": [0],
        "eval_seeds": [10],
        "train_seed_offset": 1000,
        "train_steps_by_scenario": {"crossing": 32},
        "rollout_steps": 32,
        "trainer": {
            "hidden": [8, 8],
            "epochs": 1,
            "minibatch_size": 8,
            "lr": 0.001,
            "reward_scale": 0.02,
        },
    }
    path = tmp_path / "proto.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    protocol = load_protocol(path)
    assert protocol.sampler_workers == 2
