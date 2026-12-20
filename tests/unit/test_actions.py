"""动作翻译与掩码测试。"""
from __future__ import annotations

import numpy as np
from gymnasium.spaces import MultiDiscrete

from bluesky_pettingzoo.actions.limits import PerformanceLimits
from bluesky_pettingzoo.actions.translator import DeltaActionTranslator
from bluesky_pettingzoo.core.types import StateSnapshot


def _snap(n: int = 2) -> StateSnapshot:
    z = np.zeros(n)
    return StateSnapshot(
        sim_time=0.0,
        ids=[f"AC{i:03d}" for i in range(n)],
        x=z.copy(), y=z.copy(), alt=np.array([10000.0, 1000.0])[:n], gs=z.copy(),
        hdg=z.copy(), vs=z.copy(), active=np.ones(n, dtype=bool),
        target_hdg=np.array([90.0, 90.0])[:n],
        target_spd=np.array([260.0, 120.0])[:n],
        target_alt=np.array([10000.0, 1000.0])[:n],
        target_vs=z.copy(), wp_x=z.copy(), wp_y=z.copy(), wp_alt=z.copy(),
        dist_to_goal=z.copy(), progress=z.copy(), planned_elapsed=z.copy(), xtrack_error=z.copy(),
    )


def _translator() -> DeltaActionTranslator:
    return DeltaActionTranslator(
        heading_delta=[-20.0, -5.0, 0.0, 5.0, 20.0],
        speed_delta=[-10.0, 0.0, 10.0],
        vs_delta=[-7.5, 0.0, 7.5],
        limits=PerformanceLimits(),
    )


def test_translate_delta_and_clip() -> None:
    tr = _translator()
    snap = _snap()
    # AC000 已处于 v_max，加速动作应被裁剪并标记
    cmds = tr.translate({"AC000": np.array([4, 2, 2]), "AC001": np.array([0, 0, 0])}, snap)
    assert cmds.target_hdg[0] == 110.0
    assert cmds.target_spd[0] == 260.0
    assert cmds.clipped[0, 1] is np.True_
    assert cmds.target_vs[0] == 7.5
    assert cmds.target_spd[1] == 120.0
    assert cmds.clipped[1, 1] is np.True_
    assert cmds.target_vs[1] == -7.5


def test_mask_boundaries_and_format() -> None:
    tr = _translator()
    snap = _snap()
    mask = tr.mask(snap)
    # AC000 target_spd=v_max -> 屏蔽加速；alt=10000 未到顶
    assert mask.mask_spd[0].tolist() == [1, 1, 0]
    assert mask.mask_vs[0].tolist() == [1, 1, 1]
    # AC001 target_spd=v_min -> 屏蔽减速；alt=floor -> 屏蔽下降
    assert mask.mask_spd[1].tolist() == [0, 1, 1]
    assert mask.mask_vs[1].tolist() == [0, 1, 1]
    # 航向恒可用
    assert mask.mask_hdg[0].tolist() == [1, 1, 1, 1, 1]
    for i in range(2):
        tup = mask.for_agent(i)
        assert isinstance(tup, tuple) and len(tup) == 3
        assert all(a.dtype == np.int8 for a in tup)
        # 可直接传入 MultiDiscrete.sample(mask=...)
        act = MultiDiscrete([5, 3, 3]).sample(mask=tup)
        assert act.shape == (3,)


def test_altitude_ceiling_masks_climb() -> None:
    tr = _translator()
    snap = _snap()
    snap.alt[0] = 12000.0
    snap.target_spd[0] = 200.0
    mask = tr.mask(snap)
    assert mask.mask_vs[0].tolist() == [1, 1, 0]
    assert mask.mask_spd[0].tolist() == [1, 1, 1]


def test_space_is_multidiscrete() -> None:
    sp = _translator().space()
    assert isinstance(sp, MultiDiscrete)
    assert sp.nvec.tolist() == [5, 3, 3]
