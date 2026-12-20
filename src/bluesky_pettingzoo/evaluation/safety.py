"""安全监控：独立于奖励计算间隔与安全事件。"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from bluesky_pettingzoo.core.types import (
    CollisionDetected,
    Event,
    SeparationLost,
    StateSnapshot,
)


class SafetyMonitor:
    def __init__(
        self,
        sep_horizontal: float = 9260.0,
        sep_vertical: float = 305.0,
        col_horizontal: float = 926.0,
        col_vertical: float = 61.0,
    ) -> None:
        self.sep_horizontal = float(sep_horizontal)
        self.sep_vertical = float(sep_vertical)
        self.col_horizontal = float(col_horizontal)
        self.col_vertical = float(col_vertical)
        self._reset_state()

    def _reset_state(self) -> None:
        self._los_pairs: set[tuple[str, str]] = set()
        self._col_pairs: set[tuple[str, str]] = set()
        self._pairs_seen: set[tuple[str, str]] = set()
        self._events: list[Event] = []
        self.min_separation_h = float("inf")
        self.min_separation_v = float("inf")

    def reset(self) -> None:
        self._reset_state()

    def update(self, snap: StateSnapshot) -> None:
        idx = np.flatnonzero(snap.active)
        if len(idx) < 2:
            return
        x, y, alt = snap.x, snap.y, snap.alt
        ids = snap.ids
        for a in range(len(idx)):
            i = int(idx[a])
            for b in range(a + 1, len(idx)):
                j = int(idx[b])
                pair = (ids[i], ids[j]) if ids[i] <= ids[j] else (ids[j], ids[i])
                self._pairs_seen.add(pair)
                dh = float(math.hypot(x[i] - x[j], y[i] - y[j]))
                dv = abs(float(alt[i] - alt[j]))
                self.min_separation_h = min(self.min_separation_h, dh)
                self.min_separation_v = min(self.min_separation_v, dv)
                if dh < self.sep_horizontal and dv < self.sep_vertical:
                    if pair not in self._los_pairs:
                        self._los_pairs.add(pair)
                        self._events.append(SeparationLost(snap.sim_time, ids[i]))
                if dh < self.col_horizontal and dv < self.col_vertical:
                    if pair not in self._col_pairs:
                        self._col_pairs.add(pair)
                        self._events.append(CollisionDetected(snap.sim_time, ids[i]))

    def events(self) -> list[Event]:
        return list(self._events)

    def summary(self) -> dict[str, Any]:
        n_pairs = max(1, len(self._pairs_seen))
        return {
            "collision_count": len(self._col_pairs),
            "los_count": len(self._los_pairs),
            "conflict_rate": len(self._los_pairs) / n_pairs,
            "min_separation_h": self.min_separation_h,
            "min_separation_v": self.min_separation_v,
        }
