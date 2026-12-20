"""奖励系统：加权求和 + individual/shared 混合，输出可解释分项。"""
from __future__ import annotations

import numpy as np

from bluesky_pettingzoo.core.types import ActionBatch, Event, StateSnapshot
from bluesky_pettingzoo.rewards.terms import RewardTerm


class WeightedRewardSystem:
    def __init__(
        self,
        terms: dict[str, RewardTerm],
        weights: dict[str, float],
        lam: float = 0.0,
    ) -> None:
        self.terms = terms
        self.weights = {name: float(weights.get(name, 1.0)) for name in terms}
        self.lam = float(lam)

    def term_names(self) -> list[str]:
        return list(self.terms.keys())

    def reset(self) -> None:
        for term in self.terms.values():
            term.reset()

    def compute(
        self,
        snap: StateSnapshot,
        prev: StateSnapshot,
        events: list[Event],
        active_ids: list[str],
        actions: ActionBatch,
    ) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        if not active_ids:
            return {}, {}
        idx = snap.indices_of(active_ids)
        a = len(active_ids)
        per_term: dict[str, np.ndarray] = {}
        for name, term in self.terms.items():
            val = np.asarray(term.compute(snap, prev, events, idx, actions), dtype=np.float64)
            if val.shape != (a,):
                raise ValueError(f"term {name} returned shape {val.shape}, expected {(a,)}")
            per_term[name] = val
        r_ind = np.zeros(a, dtype=np.float64)
        for name, val in per_term.items():
            r_ind += self.weights[name] * val
        r_shared = float(np.mean(r_ind)) if a > 0 else 0.0
        r_final = (1.0 - self.lam) * r_ind + self.lam * r_shared

        rewards: dict[str, float] = {}
        terms_out: dict[str, dict[str, float]] = {}
        for k, aid in enumerate(active_ids):
            rewards[aid] = float(r_final[k])
            tdict = {name: float(self.weights[name] * per_term[name][k]) for name in self.terms}
            if abs(sum(tdict.values()) - float(r_ind[k])) > 1e-6:
                raise AssertionError("reward terms do not sum to individual reward")
            terms_out[aid] = tdict
        return rewards, terms_out
