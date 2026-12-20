"""Agent 生命周期管理：ID 池、Aircraft↔Agent 映射、活动/待激活表。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bluesky_pettingzoo.core.types import (
    AgentState,
    AircraftEntered,
    AircraftLeft,
    CollisionDetected,
    Event,
    TaskCompleted,
    TerminationReason,
)


@dataclass
class AgentRecord:
    agent_id: str
    aircraft_id: str
    state: AgentState = AgentState.PENDING
    activated_at: float | None = None
    terminated_at: float | None = None
    reason: TerminationReason | None = None


class AgentManager:
    def __init__(self) -> None:
        self.pool: list[str] = []
        self._records: dict[str, AgentRecord] = {}
        self._active: list[str] = []
        self._pending: list[str] = []
        self._newly_activated: list[str] = []
        self._entry_times: dict[str, float] = {}

    def initialize(self, scenario: Any, sim_time: float = 0.0) -> None:
        """按场景航班建立 ID 池；entry_time <= 0 的航班立即激活。"""
        self.pool = []
        self._records = {}
        self._active = []
        self._pending = []
        self._newly_activated = []
        self._entry_times = {}
        for flight in scenario.flights:
            aid = flight.flight_id
            self.pool.append(aid)
            self._records[aid] = AgentRecord(agent_id=aid, aircraft_id=aid)
            self._entry_times[aid] = float(flight.entry_time)
        for aid in self.pool:
            if self._entry_times[aid] <= sim_time + 1e-9:
                self._activate(aid, sim_time)
        self._newly_activated = []

    def _activate(self, agent_id: str, sim_time: float) -> None:
        rec = self._records[agent_id]
        if rec.state is not AgentState.PENDING:
            return
        rec.state = AgentState.ACTIVE
        rec.activated_at = float(sim_time)
        if agent_id not in self._active:
            self._active.append(agent_id)
        if agent_id in self._pending:
            self._pending.remove(agent_id)
        self._newly_activated.append(agent_id)

    def _terminate(self, agent_id: str, reason: TerminationReason, sim_time: float) -> None:
        rec = self._records.get(agent_id)
        if rec is None or rec.state is AgentState.TERMINATED:
            return
        rec.state = AgentState.TERMINATED
        rec.terminated_at = float(sim_time)
        rec.reason = reason
        if agent_id in self._active:
            self._active.remove(agent_id)
        if agent_id in self._pending:
            self._pending.remove(agent_id)

    def apply_events(self, events: list[Event], sim_time: float) -> None:
        self._newly_activated = []
        for e in events:
            aid = e.aircraft_id
            if aid not in self._records:
                continue
            if isinstance(e, AircraftEntered):
                rec = self._records[aid]
                if rec.state is AgentState.PENDING and aid not in self._pending:
                    self._pending.append(aid)
            elif isinstance(e, TaskCompleted):
                self._terminate(aid, TerminationReason.COMPLETED, sim_time)
            elif isinstance(e, AircraftLeft):
                self._terminate(aid, TerminationReason.LEFT_AIRSPACE, sim_time)
            elif isinstance(e, CollisionDetected):
                self._terminate(aid, TerminationReason.COLLISION, sim_time)
        # 到达进入时刻的待激活 Agent 在本步末尾激活
        for aid in list(self._pending):
            if self._entry_times.get(aid, float("inf")) <= sim_time + 1e-9:
                self._activate(aid, sim_time)

    def on_events(self, events: list[Event], sim_time: float) -> None:
        self.apply_events(events, sim_time)

    def apply_terminations(
        self,
        terminations: dict[str, bool],
        truncations: dict[str, bool],
        reasons: dict[str, str | None],
        sim_time: float,
    ) -> None:
        """将终止判定结果同步到生命周期表（含 LoS 终止与超时截断）。"""
        for aid, done in terminations.items():
            if done:
                reason = TerminationReason(reasons.get(aid) or TerminationReason.ENGINE_ERROR.value)
                self._terminate(aid, reason, sim_time)
        for aid, done in truncations.items():
            if done:
                reason = TerminationReason(reasons.get(aid) or TerminationReason.TIMEOUT.value)
                self._terminate(aid, reason, sim_time)

    def newly_activated(self) -> list[str]:
        return list(self._newly_activated)

    def active_ids(self) -> list[str]:
        return [aid for aid in self.pool if self._records[aid].state is AgentState.ACTIVE]

    def is_active(self, agent_id: str) -> bool:
        rec = self._records.get(agent_id)
        return rec is not None and rec.state is AgentState.ACTIVE

    def index_of(self, agent_id: str) -> int:
        return self.pool.index(agent_id)

    def record_of(self, agent_id: str) -> AgentRecord:
        return self._records[agent_id]

    def reason_of(self, agent_id: str) -> str | None:
        rec = self._records.get(agent_id)
        if rec is None or rec.reason is None:
            return None
        return rec.reason.value

    def activated_at(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for aid in self._active:
            rec = self._records[aid]
            if rec.activated_at is not None:
                out[aid] = rec.activated_at
        return out

    def all_ids(self) -> list[str]:
        return list(self.pool)
