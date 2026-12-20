"""增量式动作翻译：动作 -> 目标值增量 -> 裁剪后的 CommandBatch。"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces

from bluesky_pettingzoo.actions.limits import PerformanceLimits
from bluesky_pettingzoo.actions.mask import ActionMaskBuilder
from bluesky_pettingzoo.core.types import ActionMask, CommandBatch, StateSnapshot


class DeltaActionTranslator:
    def __init__(
        self,
        heading_delta: list[float],
        speed_delta: list[float],
        vs_delta: list[float],
        limits: PerformanceLimits,
    ) -> None:
        self.heading_delta = [float(x) for x in heading_delta]
        self.speed_delta = [float(x) for x in speed_delta]
        self.vs_delta = [float(x) for x in vs_delta]
        self.limits = limits
        self._mask_builder = ActionMaskBuilder(limits)
        if not (len(self.heading_delta) == 5 and len(self.speed_delta) == 3 and len(self.vs_delta) == 3):
            raise ValueError("deltas must match MultiDiscrete([5,3,3])")

    def space(self) -> spaces.Space:
        return spaces.MultiDiscrete(np.array([5, 3, 3], dtype=np.int64))

    def mask(self, snap: StateSnapshot) -> ActionMask:
        return self._mask_builder.build(snap)

    def translate(self, actions: dict[str, np.ndarray], snap: StateSnapshot) -> CommandBatch:
        n = snap.n
        targets = np.stack([snap.target_hdg, snap.target_spd, snap.target_vs], axis=1).astype(np.float64)
        clipped = np.zeros((n, 3), dtype=bool)
        for agent, act in actions.items():
            idx = snap.index_of(agent)
            a = np.asarray(act, dtype=np.int64).reshape(-1)
            h = float(snap.target_hdg[idx]) + self.heading_delta[int(a[0])]
            spd = float(snap.target_spd[idx]) + self.speed_delta[int(a[1])]
            vs = float(snap.target_vs[idx]) + self.vs_delta[int(a[2])]
            raw = np.array([h, spd, vs], dtype=np.float64)
            clipped[idx] = self.limits.is_clipped(raw)
            targets[idx] = self.limits.clip(raw)
        return CommandBatch(
            target_hdg=targets[:, 0],
            target_spd=targets[:, 1],
            target_vs=targets[:, 2],
            clipped=clipped,
        )
