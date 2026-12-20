"""MARL 模块测试：GAE 规则、掩码网络、训练/保存/加载冒烟。"""
from __future__ import annotations

import numpy as np
import torch

from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.marl.buffer import RolloutBuffer
from bluesky_pettingzoo.marl.ippo import IPPOTrainer
from bluesky_pettingzoo.marl.mappo import MAPPOTrainer
from bluesky_pettingzoo.marl.networks import ActorNetwork, encode_obs


def _fill_buffer(truncation_at_t1: bool, termination_at_t1: bool = False) -> RolloutBuffer:
    buf = RolloutBuffer(capacity=3, n_agents=1, k=5, state_dim=1)
    zeros = np.zeros((1, 13), dtype=np.float32)
    nb = np.zeros((1, 5, 11), dtype=np.float32)
    nm = np.zeros((1, 5), dtype=np.int8)
    state = np.zeros((1,), dtype=np.float32)
    actions = np.zeros((1, 3), dtype=np.int64)
    logp = np.zeros((1,), dtype=np.float32)
    values = np.array([0.5, 0.5, 0.0], dtype=np.float32)
    boot = np.array([0.5, 0.7, 0.0], dtype=np.float32)
    rewards = np.array([1.0, 1.0, 0.0], dtype=np.float32)
    term = np.array([False, termination_at_t1, False])
    trunc = np.array([False, truncation_at_t1, False])
    valid = np.array([True, True, False])
    m1 = np.ones((1, 5), dtype=np.int8)
    m2 = np.ones((1, 3), dtype=np.int8)
    for t in range(3):
        buf.add(zeros, nb, nm, state, actions, logp, values[t : t + 1], boot[t : t + 1],
                rewards[t : t + 1], term[t : t + 1], trunc[t : t + 1], valid[t : t + 1],
                m1, m2, m2)
    return buf


def test_gae_truncation_bootstraps_and_stops_propagation() -> None:
    buf = _fill_buffer(truncation_at_t1=True)
    buf.compute_gae(gamma=1.0, lam=1.0)
    # t1: delta = 1 + 1*0.7 - 0.5 = 1.2, truncation 截断传播
    # t0: delta = 1 + 0.5 - 0.5 = 1.0, adv = 1.0 + 1.2 = 2.2
    assert buf.advantages[1, 0] == pytest.approx(1.2, abs=1e-5)
    assert buf.advantages[0, 0] == pytest.approx(2.2, abs=1e-5)
    assert buf.advantages[2, 0] == 0.0  # valid=False


def test_gae_termination_no_bootstrap() -> None:
    buf = _fill_buffer(truncation_at_t1=False, termination_at_t1=True)
    buf.compute_gae(gamma=1.0, lam=1.0)
    # t1: delta = 1 + 0 - 0.5 = 0.5
    assert buf.advantages[1, 0] == pytest.approx(0.5, abs=1e-5)


def test_actor_masks_disallowed_actions() -> None:
    net = ActorNetwork(k=5, hidden=[16], value_head=True)
    x = torch.zeros((2, 13 + 5 * 11 + 5))
    masks = (
        torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.float32),
        torch.tensor([[1, 1, 1], [0, 1, 0]], dtype=torch.float32),
        torch.tensor([[1, 1, 1], [0, 1, 1]], dtype=torch.float32),
    )
    logits, value = net(x, masks)
    assert logits[0].shape == (2, 5) and value is not None and value.shape == (2,)
    assert torch.all(logits[0][1, 2:] < -1e8)
    assert torch.all(logits[1][1, [0, 2]] < -1e8)


def test_encode_obs_shape() -> None:
    own = torch.zeros((4, 13))
    nb = torch.ones((4, 5, 11))
    nm = torch.ones((4, 5))
    x = encode_obs(own, nb, nm)
    assert x.shape == (4, 13 + 55 + 5)


def test_ippo_mappo_smoke_and_checkpoint(tmp_path) -> None:
    cfg = {
        "scenario": {"name": "crossing", "n_aircraft": 3, "seed": 0},
        "termination": {"los_tolerance": 100.0},
    }
    for cls, fname in ((IPPOTrainer, "ippo.pt"), (MAPPOTrainer, "mappo.pt")):
        env = BlueSkyParallelEnv(engine="fake", config=cfg)
        trainer = cls(env=env, hidden=[32, 32], epochs=2, minibatch_size=64, seed=0)
        buf = trainer.collect(30, seed=0)
        assert buf.valid.sum() > 0
        stats = trainer.update(buf)
        assert np.isfinite(stats["total_loss"])
        path = tmp_path / fname
        trainer.save(path)
        env2 = BlueSkyParallelEnv(engine="fake", config=cfg)
        trainer2 = cls(env=env2, hidden=[32, 32], epochs=2, minibatch_size=64, seed=0)
        trainer2.load(path)
        res1 = trainer.evaluate(seeds=[0])
        res2 = trainer2.evaluate(seeds=[0])
        assert res1["mean_episode_return"] == pytest.approx(res2["mean_episode_return"])
        assert env.action_space(env.possible_agents[0]).contains(trainer.act(
            *next(iter(env.observation_spaces.items()))[1].sample() if False else (
                {"own": np.zeros(13, np.float32), "neighbors": np.zeros((5, 11), np.float32),
                 "neighbor_mask": np.ones(5, np.int8)},
                (np.ones(5, np.int8), np.ones(3, np.int8), np.ones(3, np.int8)),
            )
        ))
        env.close()
        env2.close()


import pytest  # noqa: E402


def test_update_single_sample_minibatch_no_nan() -> None:
    cfg = {
        "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
        "termination": {"los_tolerance": 100.0},
    }
    env = BlueSkyParallelEnv(engine="fake", config=cfg)
    trainer = IPPOTrainer(env=env, hidden=[16], epochs=1, minibatch_size=1, seed=0)
    buf = trainer.collect(1, seed=0)
    stats = trainer.update(buf, epochs=1)
    assert np.isfinite(stats["total_loss"])
    env.close()


def test_gae_termination_stops_propagation_across_episode_boundary() -> None:
    """termination 步不得吸收下一 episode 的 GAE（同槽位新 episode 紧邻其后）。"""
    buf = RolloutBuffer(capacity=3, n_agents=1, k=5, state_dim=1)
    zeros = np.zeros((1, 13), dtype=np.float32)
    nb = np.zeros((1, 5, 11), dtype=np.float32)
    nm = np.zeros((1, 5), dtype=np.int8)
    state = np.zeros((1,), dtype=np.float32)
    actions = np.zeros((1, 3), dtype=np.int64)
    logp = np.zeros((1,), dtype=np.float32)
    values = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    boot = np.array([0.5, 0.0, 0.0], dtype=np.float32)
    rewards = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    term = np.array([False, True, False])
    trunc = np.array([False, False, False])
    valid = np.array([True, True, True])  # t2 为同一槽位的新 episode
    m1 = np.ones((1, 5), dtype=np.int8)
    m2 = np.ones((1, 3), dtype=np.int8)
    for t in range(3):
        buf.add(zeros, nb, nm, state, actions, logp, values[t : t + 1], boot[t : t + 1],
                rewards[t : t + 1], term[t : t + 1], trunc[t : t + 1], valid[t : t + 1],
                m1, m2, m2)
    buf.compute_gae(gamma=1.0, lam=1.0)
    # t1: delta = 1 + 0 - 0.5 = 0.5，且不叠加 t2 的 GAE
    assert buf.advantages[1, 0] == pytest.approx(0.5, abs=1e-5)
    # t0: delta = 1 + 0.5 - 0.5 = 1.0，加上 t1 的 0.5
    assert buf.advantages[0, 0] == pytest.approx(1.5, abs=1e-5)


def test_reward_scale_applied_when_collecting() -> None:
    cfg = {
        "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
        "termination": {"los_tolerance": 100.0},
    }
    env1 = BlueSkyParallelEnv(engine="fake", config=cfg)
    env2 = BlueSkyParallelEnv(engine="fake", config=cfg)
    tr1 = IPPOTrainer(env=env1, hidden=[16], seed=0, reward_scale=1.0)
    tr2 = IPPOTrainer(env=env2, hidden=[16], seed=0, reward_scale=0.5)
    # 让两个策略从相同 RNG 状态采到相同随机动作，便于逐项比较
    torch.manual_seed(123)
    b1 = tr1.collect(8, seed=0)
    torch.manual_seed(123)
    b2 = tr2.collect(8, seed=0)
    v = b1.valid
    assert np.allclose(b2.rewards[v], 0.5 * b1.rewards[v], atol=1e-6)
    env1.close()
    env2.close()


def test_run_training_cycles_scenario_seeds() -> None:
    from bluesky_pettingzoo.marl.ppo import run_training

    class _Dummy:
        def __init__(self) -> None:
            self.seeds: list[int | None] = []

        def collect(self, steps: int, seed: int | None = None):
            self.seeds.append(seed)
            return object()

        def update(self, buf, epochs=None):
            return {"total_loss": 0.0}

    dummy = _Dummy()
    out = run_training(dummy, total_steps=30, rollout_steps=10, seed=1000)  # type: ignore[arg-type]
    assert dummy.seeds == [1000, 1001, 1002]
    assert out["steps"] == 30
