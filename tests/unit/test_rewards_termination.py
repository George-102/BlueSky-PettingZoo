"""奖励与终止判定测试。"""
from __future__ import annotations

import numpy as np
import pytest

from bluesky_pettingzoo.core.types import (
    ActionBatch,
    CollisionDetected,
    StateSnapshot,
    TaskCompleted,
)
from bluesky_pettingzoo.rewards.system import WeightedRewardSystem
from bluesky_pettingzoo.rewards.terms import (
    EfficiencyTerm,
    ManeuverTerm,
    ProgressTerm,
    SafetyTerm,
    TerminalTerm,
)
from bluesky_pettingzoo.termination.manager import RuleTerminationManager


def _snap(n: int = 2, sim_time: float = 0.0, active: list[bool] | None = None) -> StateSnapshot:
    z = np.zeros(n)
    return StateSnapshot(
        sim_time=sim_time,
        ids=[f"AC{i:03d}" for i in range(n)],
        x=np.zeros(n), y=np.zeros(n), alt=np.full(n, 10000.0), gs=np.full(n, 200.0),
        hdg=z.copy(), vs=z.copy(),
        active=np.array(active if active is not None else [True] * n),
        target_hdg=z.copy(), target_spd=np.full(n, 200.0), target_alt=np.full(n, 10000.0),
        target_vs=z.copy(), wp_x=z.copy(), wp_y=z.copy(), wp_alt=z.copy(),
        dist_to_goal=np.full(n, 10000.0), progress=z.copy(), planned_elapsed=z.copy(),
        xtrack_error=z.copy(),
    )


def _actions(n: int = 2) -> ActionBatch:
    return ActionBatch(
        heading_idx=np.full(n, 2, dtype=np.int64),
        speed_idx=np.full(n, 1, dtype=np.int64),
        vertical_idx=np.full(n, 1, dtype=np.int64),
    )


def test_weighted_reward_terms_sum_and_lambda() -> None:
    terms = {
        "safety": SafetyTerm(),
        "efficiency": EfficiencyTerm(),
        "progress": ProgressTerm(),
        "maneuver": ManeuverTerm(),
        "terminal": TerminalTerm(),
    }
    weights = {k: 1.0 for k in terms}
    prev = _snap()
    nxt = _snap(sim_time=5.0)
    nxt.x = np.array([500.0, 0.0])
    system = WeightedRewardSystem(terms, weights, lam=0.0)
    rewards, term_dict = system.compute(nxt, prev, [], ["AC000", "AC001"], _actions())
    for aid in ("AC000", "AC001"):
        assert abs(sum(term_dict[aid].values()) - rewards[aid]) < 1e-6
    # λ=1 时所有 Agent 奖励等于均值
    system1 = WeightedRewardSystem(terms, weights, lam=1.0)
    r1, _ = system1.compute(nxt, prev, [], ["AC000", "AC001"], _actions())
    assert r1["AC000"] == r1["AC001"]


def test_safety_collision_penalty_counted_once() -> None:
    term = SafetyTerm(d_sep_h=9260.0, d_sep_v=305.0, c_collision=100.0)
    snap = _snap()
    snap.alt = np.array([10000.0, 10000.0])
    prev = _snap()
    out = term.compute(snap, prev, [CollisionDetected(5.0, "AC000")], np.array([0, 1]), _actions())
    assert out[0] < -100.0
    assert out[1] < 0.0  # 两机水平距离 0，同时触发 LoS hinge 惩罚


def test_progress_potential_difference() -> None:
    term = ProgressTerm(d_max=100000.0, gamma=0.99)
    prev = _snap()
    prev.dist_to_goal = np.array([20000.0, 20000.0])
    nxt = _snap(sim_time=5.0)
    nxt.dist_to_goal = np.array([10000.0, 20000.0])
    out = term.compute(nxt, prev, [], np.array([0, 1]), _actions())
    assert out[0] > 0.0
    # 原地不动时 r = (gamma - 1) * phi(prev) > 0（势函数为负）
    assert out[1] == pytest.approx((0.99 - 1.0) * (-20000.0 / 100000.0))


def test_maneuver_penalizes_change_only() -> None:
    term = ManeuverTerm(beta=0.05)
    snap = _snap()
    prev = _snap()
    acts = _actions()
    out1 = term.compute(snap, prev, [], np.array([0, 1]), acts)
    assert np.allclose(out1, 0.0)
    acts.heading_idx[0] = 0
    out2 = term.compute(snap, prev, [], np.array([0, 1]), acts)
    assert out2[0] == -0.05 and out2[1] == 0.0


def test_terminal_reward_on_completion() -> None:
    term = TerminalTerm(r_goal=50.0)
    snap = _snap()
    out = term.compute(snap, _snap(), [TaskCompleted(5.0, "AC001")], np.array([0, 1]), _actions())
    assert out.tolist() == [0.0, 50.0]


def test_termination_event_and_los_and_priority() -> None:
    mgr = RuleTerminationManager(los_tolerance=5.0, task_timeout=100.0, max_episode_time=1000.0, decision_interval=5.0)
    mgr.reset(["AC000", "AC001"])
    snap = _snap(sim_time=5.0)
    # 两机重合 -> 第一次 LoS 累计 5s，不超过 5s（> 才触发）
    t, tr, reasons = mgr.judge(snap, [], ["AC000", "AC001"], {"AC000": 0.0, "AC001": 0.0})
    assert not any(t.values()) and not any(tr.values())
    snap2 = _snap(sim_time=10.0)
    t, tr, reasons = mgr.judge(snap2, [], ["AC000", "AC001"], {"AC000": 0.0, "AC001": 0.0})
    assert t["AC000"] and reasons["AC000"] == "LOSS_OF_SEPARATION"
    assert not tr["AC000"]  # 互斥，终止优先


def test_termination_task_timeout_truncation() -> None:
    mgr = RuleTerminationManager(los_tolerance=5.0, task_timeout=50.0, max_episode_time=1000.0, decision_interval=5.0)
    mgr.reset(["AC000"])
    snap = _snap(1, sim_time=60.0)
    snap.x[0], snap.y[0] = 0.0, 0.0
    t, tr, reasons = mgr.judge(snap, [], ["AC000"], {"AC000": 0.0})
    assert not t["AC000"] and tr["AC000"]
    assert reasons["AC000"] == "TIMEOUT"


def test_termination_max_episode_time_truncates_remaining() -> None:
    mgr = RuleTerminationManager(los_tolerance=5.0, task_timeout=900.0, max_episode_time=100.0, decision_interval=5.0)
    mgr.reset(["AC000", "AC001"])
    snap = _snap(sim_time=100.0)
    snap.x = np.array([0.0, 50000.0])
    t, tr, reasons = mgr.judge(snap, [], ["AC000", "AC001"], {"AC000": 0.0, "AC001": 0.0})
    assert not any(t.values())
    assert all(tr.values())
    assert all(r == "TIMEOUT" for r in reasons.values())
