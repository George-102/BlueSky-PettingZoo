"""CPA/TCPA、邻机选择与观测构建测试。"""
from __future__ import annotations

import numpy as np
import pytest

from bluesky_pettingzoo.core.types import StateSnapshot
from bluesky_pettingzoo.observations.builder import F_NB, F_OWN, KnnObservationBuilder
from bluesky_pettingzoo.observations.cpa import CpaCalculator
from bluesky_pettingzoo.observations.selector import NeighborSelector


def _snap(n: int = 2) -> StateSnapshot:
    z = np.zeros(n)
    return StateSnapshot(
        sim_time=0.0,
        ids=[f"AC{i:03d}" for i in range(n)],
        x=z.copy(), y=z.copy(), alt=z.copy(), gs=z.copy(), hdg=z.copy(), vs=z.copy(),
        active=np.ones(n, dtype=bool),
        target_hdg=z.copy(), target_spd=z.copy(), target_alt=z.copy(), target_vs=z.copy(),
        wp_x=z.copy(), wp_y=z.copy(), wp_alt=z.copy(),
        dist_to_goal=np.full(n, 1000.0), progress=z.copy(),
        planned_elapsed=z.copy(), xtrack_error=z.copy(),
    )


def test_cpa_normal_crossing() -> None:
    calc = CpaCalculator(horizon=300.0, d_max=40000.0, sep_horizontal=9260.0)
    rel_pos = np.array([[[-10000.0, 0.0]]])  # 西侧 10km
    rel_vel = np.array([[[200.0, 0.0]]])  # 向东 200m/s
    cpa_n, tcpa_n, in_window = calc.compute(rel_pos, rel_vel)
    assert cpa_n[0, 0] == pytest.approx(0.0)
    assert tcpa_n[0, 0] == pytest.approx(50.0 / 300.0)
    assert bool(in_window[0, 0]) is True


def test_cpa_degenerate_cases_no_nan() -> None:
    calc = CpaCalculator(horizon=300.0, d_max=40000.0, sep_horizontal=9260.0)
    rel_pos = np.array([[[0.0, 0.0], [100.0, 0.0], [-1000.0, 0.0]]])
    rel_vel = np.array([[[0.0, 0.0], [0.0, 0.0], [-10.0, 0.0]]])  # 重合、静止、已过最近点
    cpa_n, tcpa_n, in_window = calc.compute(rel_pos, rel_vel)
    assert np.isfinite(cpa_n).all() and np.isfinite(tcpa_n).all()
    assert np.isfinite(in_window.astype(float)).all()
    assert tcpa_n[0, 2] == 0.0
    assert in_window[0, 2] == False  # noqa: E712


def test_neighbor_selector_excludes_invalid() -> None:
    sel = NeighborSelector("risk")
    risk = np.array([[0.9, 0.1, 0.5, 0.3]])
    valid = np.array([[False, True, False, True]])
    order, mask = sel.select(risk, valid, k=3)
    assert order.shape == (1, 3)
    assert mask[0, 0] and mask[0, 1] and not mask[0, 2]
    assert order[0, 0] == 3 and order[0, 1] == 1


def test_observation_builder_excludes_self_and_pads() -> None:
    snap = _snap(3)
    snap.x = np.array([0.0, 3000.0, 60000.0])
    snap.y = np.array([0.0, 0.0, 0.0])
    snap.alt = np.array([10000.0, 10000.0, 10000.0])
    snap.gs = np.array([200.0, 200.0, 200.0])
    snap.hdg = np.array([90.0, 270.0, 90.0])
    snap.target_hdg = snap.hdg.copy()
    snap.target_spd = snap.gs.copy()
    snap.target_alt = snap.alt.copy()
    snap.wp_x = np.array([20000.0, 20000.0, 20000.0])
    builder = KnnObservationBuilder(k=5, obs_range=40000.0)
    obs = builder.build(snap, ["AC000"])
    assert obs["AC000"]["own"].shape == (F_OWN,)
    assert obs["AC000"]["neighbors"].shape == (5, F_NB)
    mask = obs["AC000"]["neighbor_mask"]
    # AC001 在范围内且非自身；AC002 超出感知范围；自身被排除
    assert mask.tolist() == [1, 0, 0, 0, 0]
    assert np.all(np.abs(obs["AC000"]["own"]) <= 1.0)
    assert np.isfinite(obs["AC000"]["own"]).all()
    assert np.isfinite(obs["AC000"]["neighbors"]).all()
    assert builder.out_of_range_count() >= 0
    space = builder.space()
    assert space.contains(obs["AC000"])
