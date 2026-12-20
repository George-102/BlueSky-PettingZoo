"""SimClock / EventBus / 配置校验测试。"""
from __future__ import annotations

import pytest

from bluesky_pettingzoo.config.config import ConfigSchema, EnvConfig, load_config
from bluesky_pettingzoo.core.clock import SimClock
from bluesky_pettingzoo.core.events import EventBus
from bluesky_pettingzoo.core.types import AircraftEntered


def test_clock_accepts_integer_ratio() -> None:
    clock = SimClock(0.1, 5.0)
    assert clock.n_substeps == 50
    assert clock.sim_time() == 0.0
    clock.advance()
    assert clock.sim_time() == 5.0


def test_clock_rejects_non_integer_ratio() -> None:
    with pytest.raises(ValueError):
        SimClock(0.1, 0.15)


def test_event_bus_dispatch_and_clear() -> None:
    received: list[tuple[int, float]] = []

    class Sub:
        def on_events(self, events, sim_time):
            received.append((len(events), sim_time))

    bus = EventBus()
    sub = Sub()
    bus.subscribe(sub)
    bus.subscribe(sub)  # 重复订阅不重复注册
    bus.dispatch([AircraftEntered(5.0, "AC000")], sim_time=5.0)
    assert received == [(1, 5.0)]
    bus.clear()
    bus.dispatch([AircraftEntered(10.0, "AC000")], sim_time=10.0)
    assert len(received) == 1


def test_config_schema_validation() -> None:
    cfg = load_config()
    assert cfg.simulation["dt_sim"] == 0.1
    ConfigSchema.validate(cfg)
    with pytest.raises(ValueError):
        ConfigSchema.validate(EnvConfig.from_dict({"simulation": {"dt_sim": 0.1, "decision_interval": 0.15}}))
    with pytest.raises(ValueError):
        ConfigSchema.validate(EnvConfig.from_dict({"scenario": {"n_aircraft": 101}}))
    with pytest.raises(ValueError):
        ConfigSchema.validate(EnvConfig.from_dict({"reward": {"lambda": 1.5}}))
