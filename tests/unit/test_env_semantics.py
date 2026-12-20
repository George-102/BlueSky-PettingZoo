"""环境 step 语义、返回键集合、掩码时机与动作校验测试。"""
from __future__ import annotations

import math

import numpy as np
import pytest

from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv

HOLD = np.array([2, 1, 1], dtype=np.int64)


def _env(name: str = "merging", n: int = 4, **term) -> BlueSkyParallelEnv:
    cfg = {
        "scenario": {"name": name, "n_aircraft": n, "seed": 0},
        "termination": {"los_tolerance": 1000.0, "task_timeout": 900.0, "max_episode_time": 1200.0},
    }
    if term:
        cfg["termination"].update(term)
    return BlueSkyParallelEnv(engine="fake", config=cfg)


def test_reset_spaces_and_possible_agents() -> None:
    env = _env()
    pool = list(env.possible_agents)
    obs, infos = env.reset(seed=1)
    assert env.possible_agents == pool
    assert set(env.agents).issubset(set(obs.keys()))
    assert set(env.agents).issubset(set(infos.keys()))
    for aid in env.agents:
        assert env.observation_space(aid) is env.observation_space(aid)
        assert env.action_space(aid) is env.action_space(aid)
        assert env.observation_space(aid).contains(obs[aid])
        mask = infos[aid]["action_mask"]
        assert isinstance(mask, tuple) and len(mask) == 3
        assert all(m.dtype == np.int8 for m in mask)
    assert env.metadata["is_parallelizable"] is True
    assert env.state().ndim == 1


def test_new_agent_activation_and_return_semantics() -> None:
    env = _env()
    obs, infos = env.reset(seed=0)
    assert env.agents == ["AC000"]
    entry1 = env._scenario.flights[1].entry_time
    boundary = math.ceil(entry1 / 5.0 - 1e-9) * 5.0
    n_steps = int(round(boundary / 5.0))
    for step in range(1, n_steps + 1):
        actions = {a: HOLD.copy() for a in env.agents}
        obs, rew, term, trunc, infos = env.step(actions)
        if step < n_steps:
            assert "AC001" not in obs
        else:
            # 返回键集合 = 本步行动 Agent ∪ 新激活 Agent
            assert "AC000" in obs and "AC001" in obs
            assert infos["AC001"]["newly_activated"] is True
            assert rew["AC001"] == 0.0
            assert term["AC001"] is False and trunc["AC001"] is False
            assert "AC001" in env.agents


def test_action_mask_is_based_on_s_next() -> None:
    env = _env()
    obs, infos = env.reset(seed=0)
    actions = {a: HOLD.copy() for a in env.agents}
    obs, rew, term, trunc, infos = env.step(actions)
    snap = env.last_snapshot()
    expected = env._translator.mask(snap)
    for aid in env.agents:
        idx = snap.index_of(aid)
        got = infos[aid]["action_mask"]
        exp = expected.for_agent(idx)
        for g, e in zip(got, exp, strict=False):
            assert np.array_equal(g, e)


def test_action_validation_errors() -> None:
    env = _env()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step({})  # 缺少键
    with pytest.raises(ValueError):
        env.step({"AC000": HOLD, "AC999": HOLD})  # 多余键
    with pytest.raises(ValueError):
        env.step({"AC000": np.array([9, 1, 1])})  # 越界动作


def test_collision_terminates_agents_and_removes_them() -> None:
    env = _env("crossing", n=2, los_tolerance=1000.0)
    env.reset(seed=0)
    terminated = False
    for _ in range(60):
        if not env.agents:
            break
        actions = {a: HOLD.copy() for a in env.agents}
        obs, rew, term, trunc, infos = env.step(actions)
        if any(term.values()):
            terminated = True
            # 终止 Agent 在返回字典中终止为 True
            for a, done in term.items():
                if done:
                    assert infos[a]["termination_reason"] == "COLLISION"
            break
    assert terminated
    assert env.agents == []
    with pytest.raises(RuntimeError):
        env.step({})


def test_sim_time_equals_steps_times_interval() -> None:
    env = _env()
    env.reset(seed=2)
    for _ in range(3):
        if not env.agents:
            break
        env.step({a: HOLD.copy() for a in env.agents})
    assert env.sim_time == pytest.approx(env.step_count * 5.0)
    assert env.last_snapshot().sim_time == pytest.approx(env.sim_time, abs=1e-6)


def test_reset_is_deterministic() -> None:
    env = _env()
    obs1, _ = env.reset(seed=5)
    snap1 = env.last_snapshot()
    obs2, _ = env.reset(seed=5)
    snap2 = env.last_snapshot()
    assert snap1.ids == snap2.ids
    assert np.array_equal(snap1.x, snap2.x) and np.array_equal(snap1.alt, snap2.alt)
    for a in obs1:
        assert np.array_equal(obs1[a]["own"], obs2[a]["own"])


def test_state_shape_is_stable_with_partial_activation() -> None:
    env = _env("merging", 4)
    env.reset(seed=0)
    expected = (1 + 13 * 4,)
    assert env.state().shape == expected
    for _ in range(4):
        if not env.agents:
            break
        env.step({a: HOLD.copy() for a in env.agents})
        assert env.state().shape == expected


def test_straight_flight_completion_has_positive_return() -> None:
    """默认奖励尺度下：沿航路直飞完成任务应得到明显正回报（任务完成优于原地盘旋）。"""
    env = _env("crossing", 1)
    obs, infos = env.reset(seed=0)
    total = 0.0
    completed = False
    for _ in range(80):
        if not env.agents:
            break
        obs, rew, term, trunc, infos = env.step({a: HOLD.copy() for a in env.agents})
        total += sum(rew.values())
        for aid in infos:
            if term.get(aid) and str(infos[aid].get("termination_reason")).lower() == "completed":
                completed = True
    assert completed
    assert total > 20.0
    env.close()
