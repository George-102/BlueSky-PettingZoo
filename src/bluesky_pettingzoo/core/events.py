"""事件通道：收集引擎事件并在决策边界统一分发给订阅者。"""
from __future__ import annotations

from typing import Any

from bluesky_pettingzoo.core.types import Event, EventSubscriber


class EventBus:
    def __init__(self) -> None:
        self._subscribers: list[EventSubscriber] = []

    def subscribe(self, subscriber: EventSubscriber) -> None:
        if subscriber not in self._subscribers:
            self._subscribers.append(subscriber)

    def dispatch(self, events: list[Event], sim_time: float | None = None) -> None:
        if not events and sim_time is None:
            return
        t = float(events[-1].sim_time if events else (sim_time or 0.0))
        if sim_time is not None:
            t = float(sim_time)
        for sub in list(self._subscribers):
            sub.on_events(events, t)

    def clear(self) -> None:
        self._subscribers.clear()

    @property
    def subscribers(self) -> list[Any]:
        return list(self._subscribers)
