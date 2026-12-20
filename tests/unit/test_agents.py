"""AgentManager 生命周期测试。"""
from __future__ import annotations

from types import SimpleNamespace

from bluesky_pettingzoo.agents.manager import AgentManager
from bluesky_pettingzoo.core.types import (
    AgentState,
    AircraftEntered,
    AircraftLeft,
    CollisionDetected,
    TaskCompleted,
)


def _scenario():
    flights = [
        SimpleNamespace(flight_id="AC000", entry_time=0.0),
        SimpleNamespace(flight_id="AC001", entry_time=10.0),
        SimpleNamespace(flight_id="AC002", entry_time=20.0),
    ]
    return SimpleNamespace(flights=flights)


def test_initialize_activates_zero_entry_only() -> None:
    mgr = AgentManager()
    mgr.initialize(_scenario(), sim_time=0.0)
    assert mgr.all_ids() == ["AC000", "AC001", "AC002"]
    assert mgr.active_ids() == ["AC000"]
    assert mgr.record_of("AC000").state is AgentState.ACTIVE
    assert mgr.record_of("AC001").state is AgentState.PENDING
    assert mgr.newly_activated() == []


def test_entered_registered_and_activated_at_step_end() -> None:
    mgr = AgentManager()
    mgr.initialize(_scenario(), sim_time=0.0)
    mgr.apply_events([AircraftEntered(10.0, "AC001")], sim_time=5.0)
    assert not mgr.is_active("AC001")  # 未到边界
    assert mgr.newly_activated() == []
    mgr.apply_events([AircraftEntered(10.0, "AC001")], sim_time=10.0)
    assert mgr.is_active("AC001")
    assert mgr.newly_activated() == ["AC001"]


def test_termination_reasons_and_mapping() -> None:
    mgr = AgentManager()
    mgr.initialize(_scenario(), sim_time=0.0)
    mgr.apply_events([AircraftEntered(0.0, "AC001")], sim_time=10.0)
    mgr.apply_events([TaskCompleted(15.0, "AC000")], sim_time=15.0)
    assert mgr.reason_of("AC000") == "COMPLETED"
    assert mgr.record_of("AC000").state is AgentState.TERMINATED
    mgr.apply_events([AircraftLeft(16.0, "AC001")], sim_time=16.0)
    assert mgr.reason_of("AC001") == "LEFT_AIRSPACE"
    mgr.apply_events([CollisionDetected(17.0, "AC002")], sim_time=17.0)
    assert mgr.reason_of("AC002") == "COLLISION"
    assert mgr.active_ids() == []


def test_apply_terminations_updates_lifecycle() -> None:
    mgr = AgentManager()
    mgr.initialize(_scenario(), sim_time=0.0)
    mgr.apply_terminations({"AC000": True}, {"AC000": False}, {"AC000": "LOSS_OF_SEPARATION"}, 30.0)
    assert mgr.reason_of("AC000") == "LOSS_OF_SEPARATION"
    assert mgr.active_ids() == []
