"""策略抽象：与环境核心解耦。"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Policy(ABC):
    @abstractmethod
    def act(self, obs: dict[str, np.ndarray], action_mask: tuple[np.ndarray, ...]) -> np.ndarray:
        """根据单个 Agent 的观测与动作掩码返回 MultiDiscrete([5,3,3]) 动作。"""
