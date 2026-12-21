"""共享数据类型与协议接口（core.types）。

本模块只包含数据结构与协议定义，不含业务实现，也不得 import bluesky。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

import numpy as np


class TerminationReason(StrEnum):
    """Agent 终止或截断的原因。"""

    COMPLETED = "COMPLETED"
    LEFT_AIRSPACE = "LEFT_AIRSPACE"
    COLLISION = "COLLISION"
    LOSS_OF_SEPARATION = "LOSS_OF_SEPARATION"
    TIMEOUT = "TIMEOUT"
    ENGINE_ERROR = "ENGINE_ERROR"


class AgentState(StrEnum):
    PENDING = "PENDING"
    ACTIVE = "ACTIVE"
    TERMINATED = "TERMINATED"


# ---------------------------------------------------------------------------
# 几何与飞行计划
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Waypoint:
    lat: float
    lon: float
    alt: float
    speed: float


@dataclass
class AircraftSpec:
    """创建一架物理飞机所需的全部信息（SI 单位，经纬度为度）。"""

    aircraft_id: str
    lat: float
    lon: float
    alt: float
    gs: float
    hdg: float
    vs: float = 0.0
    waypoints: list[Waypoint] = field(default_factory=list)
    cruise_speed: float = 0.0
    cruise_alt: float = 0.0


@dataclass
class EngineConfig:
    """引擎/适配层共享的配置（空域范围、碰撞阈值、航点半径）。"""

    ref_lat: float = 52.0
    ref_lon: float = 4.0
    lat_min: float = 51.0
    lat_max: float = 53.0
    lon_min: float = 2.8
    lon_max: float = 5.2
    alt_min: float = 1000.0
    alt_max: float = 12000.0
    collision_horizontal: float = 926.0
    collision_vertical: float = 61.0
    waypoint_radius: float = 5000.0


# ---------------------------------------------------------------------------
# 事件
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Event:
    sim_time: float
    aircraft_id: str


@dataclass(frozen=True)
class AircraftEntered(Event):
    pass


@dataclass(frozen=True)
class AircraftLeft(Event):
    pass


@dataclass(frozen=True)
class TaskCompleted(Event):
    pass


@dataclass(frozen=True)
class CollisionDetected(Event):
    pass


@dataclass(frozen=True)
class SeparationLost(Event):
    pass


# ---------------------------------------------------------------------------
# 状态快照（SoA）
# ---------------------------------------------------------------------------
@dataclass
class EpisodeRecord:
    """一次 episode 的结果记录。"""

    episode_id: int = 0
    seed: int = 0
    scenario_fingerprint: str = ""
    steps: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    action_log: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RunMeta:
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    engine_version: str = ""
    platform_version: str = ""
    git_commit: str = ""
    protocol: dict[str, Any] | None = None
    seeds: dict[str, Any] | None = None
    shard: dict[str, Any] | None = None
    hardware: dict[str, Any] | None = None
    overrides: dict[str, Any] | None = None


@dataclass
class StateSnapshot:
    """环境内部唯一的状态视图；所有语义组件只读本对象。"""

    sim_time: float
    ids: list[str]
    x: np.ndarray
    y: np.ndarray
    alt: np.ndarray
    gs: np.ndarray
    hdg: np.ndarray
    vs: np.ndarray
    active: np.ndarray
    target_hdg: np.ndarray
    target_spd: np.ndarray
    target_alt: np.ndarray
    target_vs: np.ndarray
    wp_x: np.ndarray
    wp_y: np.ndarray
    wp_alt: np.ndarray
    dist_to_goal: np.ndarray
    progress: np.ndarray
    planned_elapsed: np.ndarray
    xtrack_error: np.ndarray

    @property
    def n(self) -> int:
        return len(self.ids)

    def index_of(self, agent_id: str) -> int:
        try:
            return self.ids.index(agent_id)
        except ValueError as exc:  # pragma: no cover - defensive
            raise KeyError(f"agent {agent_id!r} not in snapshot") from exc

    def indices_of(self, agent_ids: list[str]) -> np.ndarray:
        lookup = {aid: i for i, aid in enumerate(self.ids)}
        try:
            return np.asarray([lookup[a] for a in agent_ids], dtype=np.int64)
        except KeyError as exc:
            raise KeyError(f"agent {exc.args[0]!r} not in snapshot") from exc

    def subset(self, index_array: np.ndarray) -> StateSnapshot:
        idx = np.asarray(index_array, dtype=np.int64)
        ids = [self.ids[int(i)] for i in idx]
        return StateSnapshot(
            sim_time=self.sim_time,
            ids=ids,
            x=self.x[idx].copy(),
            y=self.y[idx].copy(),
            alt=self.alt[idx].copy(),
            gs=self.gs[idx].copy(),
            hdg=self.hdg[idx].copy(),
            vs=self.vs[idx].copy(),
            active=self.active[idx].copy(),
            target_hdg=self.target_hdg[idx].copy(),
            target_spd=self.target_spd[idx].copy(),
            target_alt=self.target_alt[idx].copy(),
            target_vs=self.target_vs[idx].copy(),
            wp_x=self.wp_x[idx].copy(),
            wp_y=self.wp_y[idx].copy(),
            wp_alt=self.wp_alt[idx].copy(),
            dist_to_goal=self.dist_to_goal[idx].copy(),
            progress=self.progress[idx].copy(),
            planned_elapsed=self.planned_elapsed[idx].copy(),
            xtrack_error=self.xtrack_error[idx].copy(),
        )


# ---------------------------------------------------------------------------
# 动作 / 指令 / 掩码
# ---------------------------------------------------------------------------
@dataclass
class ActionMask:
    """按维度的动作掩码：1 表示允许，0 表示屏蔽。"""

    mask_hdg: np.ndarray  # int8[N, 5]
    mask_spd: np.ndarray  # int8[N, 3]
    mask_vs: np.ndarray  # int8[N, 3]

    @property
    def n(self) -> int:
        return int(self.mask_hdg.shape[0])

    def for_agent(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 (int8[5], int8[3], int8[3])，可直接传入 MultiDiscrete.sample(mask=...)。"""
        return (
            self.mask_hdg[i].astype(np.int8, copy=True),
            self.mask_spd[i].astype(np.int8, copy=True),
            self.mask_vs[i].astype(np.int8, copy=True),
        )


@dataclass
class ActionBatch:
    """按池/快照下标组织的离散动作，未行动槽位保持保持动作 (2,1,1)。"""

    heading_idx: np.ndarray  # int64[N]
    speed_idx: np.ndarray  # int64[N]
    vertical_idx: np.ndarray  # int64[N]

    @classmethod
    def from_dict(
        cls,
        actions: dict[str, np.ndarray],
        active_ids: list[str],
        snapshot: StateSnapshot,
        n: int | None = None,
    ) -> ActionBatch:
        n = snapshot.n if n is None else n
        h = np.full(n, 2, dtype=np.int64)
        s = np.full(n, 1, dtype=np.int64)
        v = np.full(n, 1, dtype=np.int64)
        for agent in active_ids:
            if agent not in actions:
                continue
            a = np.asarray(actions[agent], dtype=np.int64).reshape(-1)
            i = snapshot.index_of(agent)
            h[i], s[i], v[i] = int(a[0]), int(a[1]), int(a[2])
        return cls(h, s, v)

    def for_agent(self, i: int) -> tuple[int, int, int]:
        return int(self.heading_idx[i]), int(self.speed_idx[i]), int(self.vertical_idx[i])


@dataclass
class CommandBatch:
    target_hdg: np.ndarray  # float64[N]
    target_spd: np.ndarray  # float64[N]
    target_vs: np.ndarray  # float64[N]
    clipped: np.ndarray  # bool[N, 3]

    @property
    def n(self) -> int:
        return int(self.target_hdg.shape[0])


# ---------------------------------------------------------------------------
# 协议
# ---------------------------------------------------------------------------
@runtime_checkable
class EventSubscriber(Protocol):
    def on_events(self, events: list[Event], sim_time: float) -> None: ...


@runtime_checkable
class EngineAdapter(Protocol):
    def reset(self, seed: int | None) -> None: ...

    def create_aircraft(self, spec: AircraftSpec) -> None: ...

    def apply_commands(self, batch: CommandBatch) -> None: ...

    def advance(self, dt: float) -> list[Event]: ...

    def snapshot(self) -> StateSnapshot: ...

    def close(self) -> None: ...


@runtime_checkable
class ScenarioProvider(Protocol):
    def list_scenarios(self) -> list[str]: ...

    def build(self, name: str, seed: int, **overrides: Any) -> Any: ...

    def fingerprint(self, instance: Any) -> str: ...


@runtime_checkable
class MetricsSink(Protocol):
    def on_step(
        self,
        snap: StateSnapshot,
        obs: dict[str, Any],
        rewards: dict[str, float],
        terms: dict[str, dict[str, float]],
        terminations: dict[str, bool],
        truncations: dict[str, bool],
        infos: dict[str, dict[str, Any]],
    ) -> None: ...

    def on_episode_end(self, record: Any) -> None: ...

    def flush(self) -> None: ...


__all__ = [
    "ActionBatch",
    "ActionMask",
    "AgentState",
    "AircraftEntered",
    "AircraftLeft",
    "AircraftSpec",
    "CollisionDetected",
    "CommandBatch",
    "EngineAdapter",
    "EngineConfig",
    "EpisodeRecord",
    "Event",
    "RunMeta",
    "EventSubscriber",
    "MetricsSink",
    "ScenarioProvider",
    "SeparationLost",
    "StateSnapshot",
    "TaskCompleted",
    "TerminationReason",
    "Waypoint",
]
