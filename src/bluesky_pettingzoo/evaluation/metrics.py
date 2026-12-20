"""指标聚合：多种子统计与分组。"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


class MetricsAggregator:
    @staticmethod
    def mean_std(values: list[float]) -> tuple[float, float]:
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            return 0.0, 0.0
        return float(np.mean(arr)), float(np.std(arr))

    @staticmethod
    def confidence_interval(values: list[float], level: float = 0.95) -> tuple[float, float]:
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            return 0.0, 0.0
        mean = float(np.mean(arr))
        if arr.size == 1:
            return mean, mean
        z = 1.959963984540054 if abs(level - 0.95) < 1e-9 else 1.96
        half = z * float(np.std(arr, ddof=1)) / math.sqrt(arr.size)
        return mean - half, mean + half

    @staticmethod
    def group_by(records: list[Any], key: str) -> dict[Any, list[Any]]:
        groups: dict[Any, list[Any]] = {}
        for rec in records:
            if isinstance(rec, dict):
                k = rec.get(key)
            else:
                k = getattr(rec, key, None)
            groups.setdefault(k, []).append(rec)
        return groups
