"""RolloutBuffer：处理变长 Agent 集合、终止与截断差异的 GAE。"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from bluesky_pettingzoo.marl.networks import F_NB, F_OWN


class RolloutBuffer:
    def __init__(
        self,
        capacity: int,
        n_agents: int,
        k: int = 5,
        state_dim: int = 1,
        f_own: int = F_OWN,
        f_nb: int = F_NB,
    ) -> None:
        self.capacity = int(capacity)
        self.n_agents = int(n_agents)
        self.k = int(k)
        self.state_dim = int(state_dim)
        self.obs_own = np.zeros((capacity, n_agents, f_own), dtype=np.float32)
        self.obs_neighbors = np.zeros((capacity, n_agents, k, f_nb), dtype=np.float32)
        self.obs_neighbor_mask = np.zeros((capacity, n_agents, k), dtype=np.int8)
        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, n_agents, 3), dtype=np.int64)
        self.logp = np.zeros((capacity, n_agents), dtype=np.float32)
        self.values = np.zeros((capacity, n_agents), dtype=np.float32)
        self.bootstrap_values = np.zeros((capacity, n_agents), dtype=np.float32)
        self.rewards = np.zeros((capacity, n_agents), dtype=np.float32)
        self.terminations = np.zeros((capacity, n_agents), dtype=bool)
        self.truncations = np.zeros((capacity, n_agents), dtype=bool)
        self.valid = np.zeros((capacity, n_agents), dtype=bool)
        self.mask_hdg = np.zeros((capacity, n_agents, 5), dtype=np.int8)
        self.mask_spd = np.zeros((capacity, n_agents, 3), dtype=np.int8)
        self.mask_vs = np.zeros((capacity, n_agents, 3), dtype=np.int8)
        self.advantages = np.zeros((capacity, n_agents), dtype=np.float32)
        self.returns = np.zeros((capacity, n_agents), dtype=np.float32)
        self.ptr = 0

    def clear(self) -> None:
        self.ptr = 0
        self.valid[:] = False
        self.terminations[:] = False
        self.truncations[:] = False
        self.rewards[:] = 0.0
        self.advantages[:] = 0.0
        self.returns[:] = 0.0

    def add(
        self,
        obs_own: np.ndarray,
        obs_neighbors: np.ndarray,
        obs_neighbor_mask: np.ndarray,
        state: np.ndarray,
        actions: np.ndarray,
        logp: np.ndarray,
        values: np.ndarray,
        bootstrap_values: np.ndarray,
        rewards: np.ndarray,
        terminations: np.ndarray,
        truncations: np.ndarray,
        valid: np.ndarray,
        mask_hdg: np.ndarray,
        mask_spd: np.ndarray,
        mask_vs: np.ndarray,
    ) -> None:
        if self.ptr >= self.capacity:
            raise IndexError("RolloutBuffer is full")
        t = self.ptr
        self.obs_own[t] = obs_own
        self.obs_neighbors[t] = obs_neighbors
        self.obs_neighbor_mask[t] = obs_neighbor_mask
        self.state[t] = state
        self.actions[t] = actions
        self.logp[t] = logp
        self.values[t] = values
        self.bootstrap_values[t] = bootstrap_values
        self.rewards[t] = rewards
        self.terminations[t] = terminations
        self.truncations[t] = truncations
        self.valid[t] = valid
        self.mask_hdg[t] = mask_hdg
        self.mask_spd[t] = mask_spd
        self.mask_vs[t] = mask_vs
        self.ptr += 1

    def compute_gae(self, gamma: float, lam: float) -> None:
        """valid 为 False 的槽位不参与；termination 不 bootstrap；truncation 用 V(s_next) 后截断传播。"""
        t_len = self.ptr
        adv = np.zeros((t_len, self.n_agents), dtype=np.float64)
        last = np.zeros(self.n_agents, dtype=np.float64)
        for t in range(t_len - 1, -1, -1):
            next_v = self.bootstrap_values[t]
            not_term = (~self.terminations[t]).astype(np.float64)
            delta = (
                self.rewards[t].astype(np.float64)
                + gamma * next_v.astype(np.float64) * not_term
                - self.values[t].astype(np.float64)
            )
            # 先按常规递推；termination 与 truncation 都不得把优势传播到下一 episode / 跨步
            propagated = delta + gamma * lam * last
            cut = self.terminations[t] | self.truncations[t]
            last = np.where(cut, delta, propagated)
            last = np.where(self.valid[t], last, 0.0)
            adv[t] = last
        self.advantages[:t_len] = adv.astype(np.float32)
        self.returns[:t_len] = (adv + self.values[:t_len].astype(np.float64)).astype(np.float32)

    def minibatches(self, batch_size: int) -> Iterator[dict[str, Any]]:
        import torch

        t_len = self.ptr
        valid_idx = np.argwhere(self.valid[:t_len])  # (M, 2)
        n = len(valid_idx)
        if n == 0:
            return
        perm = np.random.permutation(n)
        for start in range(0, n, batch_size):
            sel = valid_idx[perm[start : start + batch_size]]
            ts, ns = sel[:, 0], sel[:, 1]
            yield {
                "obs_own": torch.as_tensor(self.obs_own[ts, ns]),
                "obs_neighbors": torch.as_tensor(self.obs_neighbors[ts, ns]),
                "obs_neighbor_mask": torch.as_tensor(self.obs_neighbor_mask[ts, ns]),
                "state": torch.as_tensor(self.state[ts]),
                "actions": torch.as_tensor(self.actions[ts, ns]),
                "logp_old": torch.as_tensor(self.logp[ts, ns]),
                "values_old": torch.as_tensor(self.values[ts, ns]),
                "advantages": torch.as_tensor(self.advantages[ts, ns]),
                "returns": torch.as_tensor(self.returns[ts, ns]),
                "mask_hdg": torch.as_tensor(self.mask_hdg[ts, ns].astype(np.float32)),
                "mask_spd": torch.as_tensor(self.mask_spd[ts, ns].astype(np.float32)),
                "mask_vs": torch.as_tensor(self.mask_vs[ts, ns].astype(np.float32)),
            }
