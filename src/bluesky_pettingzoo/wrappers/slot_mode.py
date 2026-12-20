"""SlotModeWrapper：agents 恒等于 possible_agents，兼容固定智能体集合的训练框架。

未激活与已终止槽位返回全零观测、全 0 action_mask、奖励 0，动作被忽略。
底层 episode 结束信号折叠到 infos[agent]["episode_done"]，不改变 agents 集合。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv


class SlotModeWrapper:
    metadata = {"name": "bluesky_pettingzoo_slot", "render_modes": [], "is_parallelizable": True}

    def __init__(self, env: BlueSkyParallelEnv) -> None:
        self.env = env
        self.possible_agents = list(env.possible_agents)
        self.agents = list(self.possible_agents)
        self.observation_spaces = env.observation_spaces
        self.action_spaces = env.action_spaces
        self._zero_obs = self._make_zero_obs()
        self._last_seed: int | None = None
        self._last_options: dict[str, Any] | None = None
        self._zero_mask = (
            np.zeros(5, dtype=np.int8),
            np.zeros(3, dtype=np.int8),
            np.zeros(3, dtype=np.int8),
        )

    @property
    def unwrapped(self) -> SlotModeWrapper:
        return self

    def _make_zero_obs(self) -> dict[str, np.ndarray]:
        from typing import cast

        from gymnasium import spaces

        space = cast(spaces.Dict, self.env.observation_spaces[self.possible_agents[0]])
        own_shape = space["own"].shape
        nb_shape = space["neighbors"].shape
        mask_shape = space["neighbor_mask"].shape
        assert own_shape is not None and nb_shape is not None and mask_shape is not None
        return {
            "own": np.zeros(own_shape, dtype=np.float32),
            "neighbors": np.zeros(nb_shape, dtype=np.float32),
            "neighbor_mask": np.zeros(mask_shape, dtype=np.int8),
        }

    def observation_space(self, agent: str):
        return self.env.observation_space(agent)

    def action_space(self, agent: str):
        return self.env.action_space(agent)

    def state(self) -> np.ndarray:
        return self.env.state()

    def last_snapshot(self):
        return self.env.last_snapshot()

    @property
    def scenario_fingerprint(self) -> str:
        return self.env.scenario_fingerprint

    @property
    def sim_time(self) -> float:
        return self.env.sim_time

    @property
    def step_count(self) -> int:
        return self.env.step_count

    def render(self) -> None:
        return self.env.render()

    def close(self) -> None:
        self.env.close()

    def _zero_info(self, episode_done: bool) -> dict[str, Any]:
        return {
            "action_mask": tuple(m.copy() for m in self._zero_mask),
            "reward_terms": {},
            "termination_reason": None,
            "action_clipped": [False, False, False],
            "newly_activated": False,
            "slot_active": False,
            "episode_done": episode_done,
        }

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]]]:
        self._last_seed = seed
        self._last_options = dict(options or {})
        obs, infos = self.env.reset(seed=seed, options=options)
        self.agents = list(self.possible_agents)
        full_obs: dict[str, dict[str, np.ndarray]] = {}
        full_infos: dict[str, dict[str, Any]] = {}
        for aid in self.possible_agents:
            if aid in obs:
                full_obs[aid] = obs[aid]
                info = dict(infos[aid])
                info["slot_active"] = True
                info["episode_done"] = False
                full_infos[aid] = info
            else:
                full_obs[aid] = {k: v.copy() for k, v in self._zero_obs.items()}
                full_infos[aid] = self._zero_info(False)
        return full_obs, full_infos

    def step(
        self, actions: dict[str, np.ndarray]
    ) -> tuple[
        dict[str, dict[str, np.ndarray]],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        # 底层 episode 已结束时自动重开一局（槽位模式对上层保持恒定智能体集合）
        if not self.env.agents:
            self.env.reset(seed=self._last_seed, options=self._last_options)
        active = set(self.env.agents)
        sub_actions = {aid: actions[aid] for aid in active if aid in actions}
        obs, rewards, _term, _trunc, infos = self.env.step(sub_actions)
        episode_done = len(self.env.agents) == 0
        full_obs: dict[str, dict[str, np.ndarray]] = {}
        full_rew: dict[str, float] = {}
        full_term: dict[str, bool] = {}
        full_trunc: dict[str, bool] = {}
        full_infos: dict[str, dict[str, Any]] = {}
        for aid in self.possible_agents:
            if aid in obs and aid in self.env.agents:
                full_obs[aid] = obs[aid]
                full_rew[aid] = float(rewards.get(aid, 0.0))
                info = dict(infos[aid])
                info["slot_active"] = True
                info["episode_done"] = episode_done
                full_infos[aid] = info
            else:
                full_obs[aid] = {k: v.copy() for k, v in self._zero_obs.items()}
                full_rew[aid] = 0.0
                info = self._zero_info(episode_done)
                if aid in infos:
                    info["termination_reason"] = infos[aid].get("termination_reason")
                    info["newly_activated"] = bool(infos[aid].get("newly_activated", False))
                full_infos[aid] = info
            full_term[aid] = False
            full_trunc[aid] = False
        self.agents = list(self.possible_agents)
        return full_obs, full_rew, full_term, full_trunc, full_infos
