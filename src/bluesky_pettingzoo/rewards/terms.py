"""五个奖励项：Safety / Efficiency / Progress / Maneuver / Terminal。"""
from __future__ import annotations

import numpy as np

from bluesky_pettingzoo.core.types import (
    ActionBatch,
    CollisionDetected,
    Event,
    StateSnapshot,
    TaskCompleted,
)
from bluesky_pettingzoo.observations.cpa import CpaCalculator


class RewardTerm:
    name: str = "base"

    def compute(
        self,
        snap: StateSnapshot,
        prev: StateSnapshot,
        events: list[Event],
        idx: np.ndarray,
        actions: ActionBatch,
    ) -> np.ndarray:
        raise NotImplementedError

    def reset(self) -> None:
        return None


class SafetyTerm(RewardTerm):
    name = "safety"

    def __init__(
        self,
        d_sep_h: float = 9260.0,
        d_sep_v: float = 305.0,
        alpha: float = 0.05,
        c_collision: float = 100.0,
        horizon: float = 300.0,
    ) -> None:
        self.d_sep_h = float(d_sep_h)
        self.d_sep_v = float(d_sep_v)
        self.alpha = float(alpha)
        self.c_collision = float(c_collision)
        self.horizon = float(horizon)
        self._cpa = CpaCalculator(self.horizon, self.d_sep_h, self.d_sep_h)

    def compute(self, snap, prev, events, idx, actions) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        out = np.zeros(len(idx), dtype=np.float64)
        active_idx = np.flatnonzero(snap.active)
        if len(active_idx) >= 2:
            x, y, alt = snap.x, snap.y, snap.alt
            hdg = np.radians(snap.hdg)
            vx = snap.gs * np.sin(hdg)
            vy = snap.gs * np.cos(hdg)
            for k, i in enumerate(idx):
                others = active_idx[active_idx != i]
                if len(others) == 0:
                    continue
                dx = x[others] - x[i]
                dy = y[others] - y[i]
                dz = alt[others] - alt[i]
                dh = np.hypot(dx, dy)
                dv = np.abs(dz)
                los = (dh < self.d_sep_h) & (dv < self.d_sep_v)
                pen = np.where(los, -(self.d_sep_h - dh) / self.d_sep_h, 0.0)
                rest = ~los
                if np.any(rest):
                    rel_pos = np.stack([dx[rest], dy[rest]], axis=-1)
                    rel_vel = np.stack([vx[others][rest] - vx[i], vy[others][rest] - vy[i]], axis=-1)
                    cpa_n, _tcpa_n, in_window = self._cpa.compute(rel_pos, rel_vel)
                    cpa_phys = cpa_n * self.d_sep_h
                    conflict = np.where(
                        in_window, -self.alpha * np.exp(-cpa_phys / self.d_sep_h), 0.0
                    )
                    pen = pen.copy()
                    pen[rest] = conflict
                out[k] = float(np.sum(pen))
        for e in events:
            if isinstance(e, CollisionDetected):
                for k, i in enumerate(idx):
                    if snap.ids[i] == e.aircraft_id:
                        out[k] -= self.c_collision
        return out


class ProgressTerm(RewardTerm):
    name = "progress"

    def __init__(self, d_max: float = 20000.0, gamma: float = 0.99) -> None:
        self.d_max = float(d_max)
        self.gamma = float(gamma)

    def potential(self, snap: StateSnapshot, idx: np.ndarray) -> np.ndarray:
        return -snap.dist_to_goal[idx] / self.d_max

    def compute(self, snap, prev, events, idx, actions) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        agent_ids = [snap.ids[i] for i in idx]
        try:
            prev_idx = prev.indices_of(agent_ids)
        except KeyError:
            prev_idx = None
        phi_next = self.potential(snap, idx)
        phi_prev = np.zeros(len(idx), dtype=np.float64)
        if prev_idx is not None:
            for k, pid in enumerate(prev_idx):
                if prev.ids[pid] == agent_ids[k]:
                    phi_prev[k] = self.potential(prev, np.asarray([pid]))[0]
        return self.gamma * phi_next - phi_prev


class EfficiencyTerm(RewardTerm):
    name = "efficiency"

    def __init__(self, scale_delay: float = 300.0, scale_xtrack: float = 100000.0) -> None:
        self.scale_delay = float(scale_delay)
        self.scale_xtrack = float(scale_xtrack)

    def compute(self, snap, prev, events, idx, actions) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        agent_ids = [snap.ids[i] for i in idx]
        delay_next = snap.sim_time - snap.planned_elapsed[idx]
        delay_prev = np.zeros(len(idx), dtype=np.float64)
        try:
            prev_idx = prev.indices_of(agent_ids)
            delay_prev = prev.sim_time - prev.planned_elapsed[prev_idx]
        except KeyError:
            pass
        return (
            -(delay_next - delay_prev) / self.scale_delay
            - snap.xtrack_error[idx] / self.scale_xtrack
        )


class ManeuverTerm(RewardTerm):
    name = "maneuver"

    def __init__(self, beta: float = 0.05) -> None:
        self.beta = float(beta)
        self._prev_action: dict[str, tuple[int, int, int]] = {}

    def reset(self) -> None:
        self._prev_action = {}

    def compute(self, snap, prev, events, idx, actions) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        out = np.zeros(len(idx), dtype=np.float64)
        for k, i in enumerate(idx):
            aid = snap.ids[i]
            cur = actions.for_agent(i)
            prev_act = self._prev_action.get(aid, (2, 1, 1))
            if cur != prev_act:
                out[k] = -self.beta
            self._prev_action[aid] = cur
        return out


class TerminalTerm(RewardTerm):
    name = "terminal"

    def __init__(self, r_goal: float = 50.0) -> None:
        self.r_goal = float(r_goal)

    def compute(self, snap, prev, events, idx, actions) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        out = np.zeros(len(idx), dtype=np.float64)
        completed = {e.aircraft_id for e in events if isinstance(e, TaskCompleted)}
        if completed:
            for k, i in enumerate(idx):
                if snap.ids[i] in completed:
                    out[k] = self.r_goal
        return out
