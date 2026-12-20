"""特征归一化与越界统计。"""
from __future__ import annotations

import numpy as np


class FeatureNormalizer:
    def __init__(self, scales: np.ndarray) -> None:
        self.scales = np.asarray(scales, dtype=np.float64)
        self._out_of_range = 0

    def transform(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=np.float64)
        scaled = raw / self.scales
        self._out_of_range += int(np.sum(np.abs(scaled) > 1.0))
        return np.clip(scaled, -1.0, 1.0)

    def out_of_range_count(self) -> int:
        return self._out_of_range

    def reset_count(self) -> None:
        self._out_of_range = 0
