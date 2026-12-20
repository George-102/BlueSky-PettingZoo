"""StatsWrapper：汇总 episode 级统计。"""
from __future__ import annotations

from typing import Any

import numpy as np


class StatsWrapper:
    """记录每个 Agent 的累计奖励、步数与最近 episode 统计。"""

    def __init__(self, env: Any) -> None:
        self.env = env
        self.episode_returns: dict[str, float] = {}
        self.episode_steps: int = 0
        self.last_episode: dict[str, Any] = {}

    @property
    def unwrapped(self) -> Any:
        return self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self, *args: Any, **kwargs: Any):
        self.episode_returns = {}
        self.episode_steps = 0
        return self.env.reset(*args, **kwargs)

    def step(self, actions: dict[str, np.ndarray]):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        self.episode_steps += 1
        for aid, r in rewards.items():
            self.episode_returns[aid] = self.episode_returns.get(aid, 0.0) + float(r)
        if not self.env.agents:
            self.last_episode = {
                "steps": self.episode_steps,
                "returns": dict(self.episode_returns),
                "mean_return": float(np.mean(list(self.episode_returns.values())))
                if self.episode_returns
                else 0.0,
            }
        return obs, rewards, terminations, truncations, infos
