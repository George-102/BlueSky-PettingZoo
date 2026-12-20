"""FakeEngine：纯 numpy 运动学引擎，供单元测试与 API 合规测试使用。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from bluesky_pettingzoo.bluesky_adapter.route import RouteInfo, RouteTracker
from bluesky_pettingzoo.core.geo import latlon_to_local, local_to_latlon, wrap_180, wrap_deg
from bluesky_pettingzoo.core.types import (
    AircraftLeft,
    AircraftSpec,
    CollisionDetected,
    CommandBatch,
    EngineConfig,
    Event,
    StateSnapshot,
    TaskCompleted,
)


@dataclass
class _FakeAC:
    spec: AircraftSpec
    x: float
    y: float
    alt: float
    gs: float
    hdg: float
    vs: float
    target_hdg: float
    target_spd: float
    target_alt: float
    target_vs: float
    route: RouteTracker
    info: RouteInfo = field(default_factory=RouteInfo)
    active: bool = True
    done: bool = False


class FakeEngine:
    """确定性运动学实现：转弯率、加速度、垂直加速度均为常数。"""

    def __init__(
        self,
        config: EngineConfig | None = None,
        dt_sim: float = 0.1,
        turn_rate: float = 3.0,
        accel: float = 2.0,
        vs_accel: float = 1.5,
    ) -> None:
        self.cfg = config or EngineConfig()
        self.dt_sim = float(dt_sim)
        self.turn_rate = float(turn_rate)
        self.accel = float(accel)
        self.vs_accel = float(vs_accel)
        self._acs: dict[str, _FakeAC] = {}
        self._order: list[str] = []
        self._sim_time = 0.0
        self._seed: int | None = None

    def reset(self, seed: int | None = None) -> None:
        self._acs = {}
        self._order = []
        self._sim_time = 0.0
        self._seed = seed

    def create_aircraft(self, spec: AircraftSpec) -> None:
        if spec.aircraft_id in self._acs:
            raise ValueError(f"aircraft {spec.aircraft_id!r} already exists")
        x, y = latlon_to_local(spec.lat, spec.lon, self.cfg.ref_lat, self.cfg.ref_lon)
        route = RouteTracker(
            spec.waypoints, self.cfg, planned_speed=spec.cruise_speed or spec.gs
        )
        info = route.update(x, y, spec.alt, spec.gs)
        if spec.waypoints and len(spec.waypoints) >= 2:
            hdg = info.bearing_to_wp
        else:
            hdg = spec.hdg
        target_alt = spec.cruise_alt or spec.alt
        ac = _FakeAC(
            spec=spec,
            x=x,
            y=y,
            alt=float(spec.alt),
            gs=float(spec.gs),
            hdg=wrap_deg(float(hdg)),
            vs=float(spec.vs),
            target_hdg=wrap_deg(float(hdg)),
            target_spd=float(spec.gs),
            target_alt=float(target_alt),
            target_vs=float(spec.vs),
            route=route,
            info=info,
        )
        self._acs[spec.aircraft_id] = ac
        self._order.append(spec.aircraft_id)

    def apply_commands(self, batch: CommandBatch) -> None:
        for i, aid in enumerate(self._order):
            if i >= batch.n:
                break
            ac = self._acs[aid]
            if ac.done:
                continue
            ac.target_hdg = wrap_deg(float(batch.target_hdg[i]))
            ac.target_spd = float(batch.target_spd[i])
            ac.target_vs = float(batch.target_vs[i])

    def advance(self, dt: float) -> list[Event]:
        if abs(dt - self.dt_sim) > 1e-9:
            raise ValueError(f"FakeEngine only supports dt={self.dt_sim}, got {dt}")
        self._sim_time += dt
        events: list[Event] = []
        for aid in self._order:
            ac = self._acs[aid]
            if ac.done:
                continue
            # 航向：按转弯率转向目标航向
            dhdg = wrap_180(ac.target_hdg - ac.hdg)
            max_turn = self.turn_rate * dt
            if abs(dhdg) <= max_turn:
                ac.hdg = ac.target_hdg
            else:
                ac.hdg = wrap_deg(ac.hdg + math.copysign(max_turn, dhdg))
            # 速度
            dspd = ac.target_spd - ac.gs
            max_dv = self.accel * dt
            if abs(dspd) <= max_dv:
                ac.gs = ac.target_spd
            else:
                ac.gs += math.copysign(max_dv, dspd)
            # 垂直速度与高度
            dvs = ac.target_vs - ac.vs
            max_dvs = self.vs_accel * dt
            if abs(dvs) <= max_dvs:
                ac.vs = ac.target_vs
            else:
                ac.vs += math.copysign(max_dvs, dvs)
            ac.alt += ac.vs * dt
            if ac.alt >= self.cfg.alt_max:
                ac.alt = self.cfg.alt_max
                ac.vs = 0.0
            elif ac.alt <= self.cfg.alt_min:
                ac.alt = self.cfg.alt_min
                ac.vs = 0.0
            # 位置
            hdg_rad = math.radians(ac.hdg)
            ac.x += ac.gs * math.sin(hdg_rad) * dt
            ac.y += ac.gs * math.cos(hdg_rad) * dt
            # 航路
            ac.info = ac.route.update(ac.x, ac.y, ac.alt, ac.gs)
            if ac.info.completed:
                events.append(TaskCompleted(self._sim_time, aid))
                ac.done = True
                ac.active = False
                continue
            # 离开空域
            lat, lon = local_to_latlon(ac.x, ac.y, self.cfg.ref_lat, self.cfg.ref_lon)
            if not (
                self.cfg.lat_min <= lat <= self.cfg.lat_max
                and self.cfg.lon_min <= lon <= self.cfg.lon_max
                and self.cfg.alt_min <= ac.alt <= self.cfg.alt_max
            ):
                events.append(AircraftLeft(self._sim_time, aid))
                ac.done = True
                ac.active = False
        # 碰撞检测（仅活动飞机）
        active_ids = [aid for aid in self._order if not self._acs[aid].done]
        collided: set[str] = set()
        for i, a in enumerate(active_ids):
            for b in active_ids[i + 1 :]:
                if a in collided or b in collided:
                    continue
                aa, bb = self._acs[a], self._acs[b]
                dh = math.hypot(aa.x - bb.x, aa.y - bb.y)
                dv = abs(aa.alt - bb.alt)
                if dh < self.cfg.collision_horizontal and dv < self.cfg.collision_vertical:
                    events.append(CollisionDetected(self._sim_time, a))
                    events.append(CollisionDetected(self._sim_time, b))
                    collided.add(a)
                    collided.add(b)
        for aid in collided:
            self._acs[aid].done = True
            self._acs[aid].active = False
        return events

    def snapshot(self) -> StateSnapshot:
        n = len(self._order)
        ids = list(self._order)
        arr = {k: np.zeros(n, dtype=np.float64) for k in (
            "x", "y", "alt", "gs", "hdg", "vs",
            "target_hdg", "target_spd", "target_alt", "target_vs",
            "wp_x", "wp_y", "wp_alt", "dist_to_goal", "progress",
            "planned_elapsed", "xtrack_error",
        )}
        active = np.zeros(n, dtype=bool)
        for i, aid in enumerate(self._order):
            ac = self._acs[aid]
            arr["x"][i], arr["y"][i] = ac.x, ac.y
            arr["alt"][i], arr["gs"][i], arr["hdg"][i], arr["vs"][i] = ac.alt, ac.gs, ac.hdg, ac.vs
            arr["target_hdg"][i], arr["target_spd"][i] = ac.target_hdg, ac.target_spd
            arr["target_alt"][i], arr["target_vs"][i] = ac.target_alt, ac.target_vs
            arr["wp_x"][i], arr["wp_y"][i], arr["wp_alt"][i] = ac.info.wp_x, ac.info.wp_y, ac.info.wp_alt
            arr["dist_to_goal"][i] = ac.info.dist_to_goal
            arr["progress"][i] = ac.info.progress
            arr["planned_elapsed"][i] = ac.info.planned_elapsed
            arr["xtrack_error"][i] = ac.info.xtrack_error
            active[i] = ac.active
        return StateSnapshot(sim_time=self._sim_time, ids=ids, active=active, **arr)

    def close(self) -> None:
        self._acs = {}
        self._order = []
