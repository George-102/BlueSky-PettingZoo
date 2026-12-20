"""邻机选择：按风险评分或纯距离选出 K 个有效邻机。"""
from __future__ import annotations

import numpy as np


class NeighborSelector:
    def __init__(self, criterion: str = "risk") -> None:
        if criterion not in ("risk", "distance"):
            raise ValueError("criterion must be 'risk' or 'distance'")
        self.criterion = criterion

    def score(
        self,
        dx: np.ndarray,
        dy: np.ndarray,
        dz: np.ndarray,
        cpa_n: np.ndarray,
        tcpa_n: np.ndarray,
        in_window: np.ndarray,
    ) -> np.ndarray:
        if self.criterion == "distance":
            return -np.sqrt(dx * dx + dy * dy + dz * dz)
        return (1.0 - cpa_n) + (1.0 - tcpa_n) + 10.0 * in_window.astype(np.float64)

    def select(
        self, risk: np.ndarray, valid: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回 (index[A, K], mask[A, K] bool)。无效候选不参与排序。"""
        risk = np.asarray(risk, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        a, m = risk.shape
        masked = np.where(valid, risk, -np.inf)
        if m == 0:
            return np.zeros((a, k), dtype=np.int64), np.zeros((a, k), dtype=bool)
        order = np.argsort(-masked, axis=1, kind="stable")[:, : min(k, m)]
        if order.shape[1] < k:
            pad = np.zeros((a, k - order.shape[1]), dtype=np.int64)
            order = np.concatenate([order, pad], axis=1)
        sel_risk = np.take_along_axis(masked, order, axis=1)
        mask = np.take_along_axis(valid, order, axis=1) & np.isfinite(sel_risk)
        return order.astype(np.int64), mask
