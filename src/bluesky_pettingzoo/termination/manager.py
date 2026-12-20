"""终止与截断判定。"""
from __future__ import annotations

import numpy as np

from bluesky_pettingzoo.core.types import (
    AircraftLeft,
    CollisionDetected,
    Event,
    StateSnapshot,
    TaskCompleted,
    TerminationReason,
)


class RuleTerminationManager:
    def __init__(
        self,
        sep_horizontal: float = 9260.0,
        sep_vertical: float = 305.0,
        los_tolerance: float = 3.0,
        task_timeout: float = 900.0,
        max_episode_time: float = 1200.0,
        decision_interval: float = 5.0,
    ) -> None:
        self.sep_horizontal = float(sep_horizontal)
        self.sep_vertical = float(sep_vertical)
        self.los_tolerance = float(los_tolerance)
        self.task_timeout = float(task_timeout)
        self.max_episode_time = float(max_episode_time)
        self.decision_interval = float(decision_interval)
        self._los_duration: dict[str, float] = {}
        self._finished: set[str] = set()
        self._all_agent_ids: list[str] = []

    def reset(self, all_agent_ids: list[str] | None = None) -> None:
        self._los_duration = {}
        self._finished = set()
        self._all_agent_ids = list(all_agent_ids or [])

    def judge(
        self,
        snap: StateSnapshot,
        events: list[Event],
        active_ids: list[str],
        activated_at: dict[str, float],
    ) -> tuple[dict[str, bool], dict[str, bool], dict[str, str | None]]:
        terminations = {aid: False for aid in active_ids}
        truncations = {aid: False for aid in active_ids}
        reasons: dict[str, str | None] = {aid: None for aid in active_ids}

        # 1) 事件驱动置位 termination
        event_reason: dict[str, TerminationReason] = {}
        for e in events:
            if isinstance(e, TaskCompleted):
                event_reason[e.aircraft_id] = TerminationReason.COMPLETED
            elif isinstance(e, AircraftLeft):
                event_reason[e.aircraft_id] = TerminationReason.LEFT_AIRSPACE
            elif isinstance(e, CollisionDetected):
                event_reason.setdefault(e.aircraft_id, TerminationReason.COLLISION)
        for aid in active_ids:
            if aid in event_reason:
                terminations[aid] = True
                reasons[aid] = event_reason[aid].value

        # 2) 基于快照累计 LoS 持续时长
        active_idx = np.flatnonzero(snap.active)
        in_los: dict[str, bool] = {aid: False for aid in active_ids}
        if len(active_idx) >= 2:
            x, y, alt = snap.x, snap.y, snap.alt
            ids = snap.ids
            for a_pos in range(len(active_idx)):
                i = int(active_idx[a_pos])
                for b_pos in range(a_pos + 1, len(active_idx)):
                    j = int(active_idx[b_pos])
                    dh = float(np.hypot(x[i] - x[j], y[i] - y[j]))
                    dv = abs(float(alt[i] - alt[j]))
                    if dh < self.sep_horizontal and dv < self.sep_vertical:
                        if ids[i] in in_los:
                            in_los[ids[i]] = True
                        if ids[j] in in_los:
                            in_los[ids[j]] = True
        for aid in active_ids:
            if in_los[aid]:
                self._los_duration[aid] = self._los_duration.get(aid, 0.0) + self.decision_interval
            else:
                self._los_duration[aid] = 0.0
            if (
                not terminations[aid]
                and self._los_duration[aid] > self.los_tolerance + 1e-9
            ):
                terminations[aid] = True
                reasons[aid] = TerminationReason.LOSS_OF_SEPARATION.value

        # 3) 个体任务超时截断
        for aid in active_ids:
            if terminations[aid]:
                continue
            act_t = activated_at.get(aid)
            if act_t is not None and snap.sim_time - act_t > self.task_timeout + 1e-9:
                truncations[aid] = True
                reasons[aid] = TerminationReason.TIMEOUT.value

        # 4) episode 结束条件
        for aid in active_ids:
            if terminations[aid] or truncations[aid]:
                self._finished.add(aid)
        all_done = bool(self._all_agent_ids) and all(a in self._finished for a in self._all_agent_ids)
        time_up = snap.sim_time >= self.max_episode_time - 1e-9
        if time_up and not all_done:
            for aid in active_ids:
                if not terminations[aid] and not truncations[aid]:
                    truncations[aid] = True
                    reasons[aid] = TerminationReason.TIMEOUT.value
                    self._finished.add(aid)
        return terminations, truncations, reasons
