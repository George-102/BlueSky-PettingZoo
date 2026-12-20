"""CPA/TCPA 向量化计算。"""
from __future__ import annotations

import numpy as np


class CpaCalculator:
    def __init__(self, horizon: float, d_max: float, sep_horizontal: float, eps: float = 1e-9) -> None:
        self.horizon = float(horizon)
        self.d_max = float(d_max)
        self.sep_horizontal = float(sep_horizontal)
        self.eps = float(eps)

    def compute(
        self, rel_pos: np.ndarray, rel_vel: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """rel_pos/rel_vel 形状 (..., 2)，返回 (cpa_n, tcpa_n, in_window)。"""
        rel_pos = np.asarray(rel_pos, dtype=np.float64)
        rel_vel = np.asarray(rel_vel, dtype=np.float64)
        vv = np.sum(rel_vel * rel_vel, axis=-1)
        dot = np.sum(rel_pos * rel_vel, axis=-1)
        dist = np.sqrt(np.maximum(np.sum(rel_pos * rel_pos, axis=-1), 0.0))

        still = vv < self.eps
        safe_vv = np.where(still, 1.0, vv)
        tcpa_raw = np.where(still, 0.0, -dot / safe_vv)
        past = tcpa_raw < 0.0
        tcpa_clip = np.where(past, 0.0, tcpa_raw)
        closest = rel_pos + rel_vel * tcpa_clip[..., None]
        cpa_closest = np.sqrt(np.maximum(np.sum(closest * closest, axis=-1), 0.0))
        cpa = np.where(still | past, dist, cpa_closest)

        cpa_n = np.clip(cpa / self.d_max, 0.0, 1.0)
        tcpa_n = np.clip(tcpa_clip / self.horizon, 0.0, 1.0)
        in_window = (tcpa_raw > 0.0) & (tcpa_raw < self.horizon) & (cpa < self.sep_horizontal)
        # 保证无 nan/inf
        cpa_n = np.nan_to_num(cpa_n, nan=0.0, posinf=1.0, neginf=0.0)
        tcpa_n = np.nan_to_num(tcpa_n, nan=0.0, posinf=1.0, neginf=0.0)
        return cpa_n, tcpa_n, in_window
