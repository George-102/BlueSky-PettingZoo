"""动作掩码构建：按维度的 int8 0/1 掩码。"""
from __future__ import annotations

import numpy as np

from bluesky_pettingzoo.actions.limits import PerformanceLimits
from bluesky_pettingzoo.core.types import ActionMask, StateSnapshot


class ActionMaskBuilder:
    def __init__(self, limits: PerformanceLimits) -> None:
        self.limits = limits

    def build(self, snap: StateSnapshot) -> ActionMask:
        n = snap.n
        lim = self.limits
        mask_hdg = np.zeros((n, 5), dtype=np.int8)
        mask_spd = np.zeros((n, 3), dtype=np.int8)
        mask_vs = np.zeros((n, 3), dtype=np.int8)
        eps = 1e-9
        for i in range(n):
            if not snap.active[i]:
                continue
            # 航向：全部可用
            mask_hdg[i, :] = 1
            # 速度：保持恒可用；到达边界屏蔽加速/减速
            mask_spd[i, 1] = 1
            if snap.target_spd[i] > lim.v_min + eps:
                mask_spd[i, 0] = 1
            if snap.target_spd[i] < lim.v_max - eps:
                mask_spd[i, 2] = 1
            # 垂直：保持恒可用；高度到达边界屏蔽爬升/下降
            mask_vs[i, 1] = 1
            if snap.alt[i] > lim.alt_floor + eps:
                mask_vs[i, 0] = 1
            if snap.alt[i] < lim.alt_ceiling - eps:
                mask_vs[i, 2] = 1
        return ActionMask(mask_hdg=mask_hdg, mask_spd=mask_spd, mask_vs=mask_vs)
