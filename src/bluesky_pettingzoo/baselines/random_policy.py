"""随机基线：遵守动作掩码。"""
from __future__ import annotations

import numpy as np

from bluesky_pettingzoo.baselines.policy import Policy

HOLD = (2, 1, 1)


class RandomPolicy(Policy):
    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: dict[str, np.ndarray], action_mask: tuple[np.ndarray, ...]) -> np.ndarray:
        out = np.array(HOLD, dtype=np.int64)
        for dim, mask in enumerate(action_mask):
            allowed = np.flatnonzero(np.asarray(mask) == 1)
            if allowed.size > 0:
                out[dim] = int(self.rng.choice(allowed))
        return out
