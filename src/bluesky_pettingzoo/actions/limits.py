"""性能边界与裁剪。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PerformanceLimits:
    v_min: float = 120.0
    v_max: float = 260.0
    alt_floor: float = 1000.0
    alt_ceiling: float = 12000.0
    vs_min: float = -15.0
    vs_max: float = 15.0
    turn_rate: float = 3.0

    @classmethod
    def from_dict(cls, d: dict) -> PerformanceLimits:
        return cls(**{k: float(v) for k, v in d.items() if k in cls.__dataclass_fields__})

    def clip(self, target: np.ndarray) -> np.ndarray:
        """target 形状 (..., 3)：[target_hdg, target_spd, target_vs]。"""
        t = np.array(target, dtype=np.float64, copy=True)
        t[..., 0] = t[..., 0] % 360.0
        t[..., 1] = np.clip(t[..., 1], self.v_min, self.v_max)
        t[..., 2] = np.clip(t[..., 2], self.vs_min, self.vs_max)
        return t

    def is_clipped(self, target: np.ndarray) -> np.ndarray:
        t = np.asarray(target, dtype=np.float64)
        out = np.zeros(t.shape, dtype=bool)
        out[..., 1] = (t[..., 1] < self.v_min) | (t[..., 1] > self.v_max)
        out[..., 2] = (t[..., 2] < self.vs_min) | (t[..., 2] > self.vs_max)
        return out
