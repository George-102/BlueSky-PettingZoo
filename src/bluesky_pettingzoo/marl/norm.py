"""RunningMeanStd：训练期在线统计、推理期冻结的归一化器（marl-005）。"""
from __future__ import annotations

from typing import Any

import numpy as np


class RunningMeanStd:
    """按样本数加权的均值/方差统计；只在调用 ``update`` 时变化。"""

    def __init__(
        self, shape: tuple[int, ...] | int, epsilon: float = 1e-4, clip: float = 10.0
    ) -> None:
        dims = (int(shape),) if isinstance(shape, int) else tuple(int(s) for s in shape)
        self.mean = np.zeros(dims, dtype=np.float64)
        self.var = np.ones(dims, dtype=np.float64)
        self.count = float(epsilon)
        self.epsilon = float(epsilon)
        self.clip = float(clip)

    def update(self, x: np.ndarray) -> None:
        """用一批样本更新统计量；空批次不产生变化。"""
        arr = np.asarray(x, dtype=np.float64)
        if arr.size == 0:
            return
        if arr.ndim == 1:
            arr = arr[None, :]
        batch_mean = arr.mean(axis=0)
        batch_var = arr.var(axis=0)
        batch_count = float(arr.shape[0])
        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * (batch_count / total)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * (self.count * batch_count / total)
        self.var = np.maximum(m2 / total, self.epsilon)
        self.count = total

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """用当前冻结统计量归一化并裁剪到 [-clip, clip]。"""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        out = (arr - self.mean) / np.sqrt(self.var + self.epsilon)
        return np.clip(out, -self.clip, self.clip)

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": self.count,
            "epsilon": self.epsilon,
            "clip": self.clip,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64).copy()
        self.var = np.asarray(state["var"], dtype=np.float64).copy()
        self.count = float(state["count"])
        if "epsilon" in state:
            self.epsilon = float(state["epsilon"])
        if "clip" in state:
            self.clip = float(state["clip"])
