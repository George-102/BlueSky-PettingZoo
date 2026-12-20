"""BlueSkyAdapter：全项目唯一直接驱动 BlueSky 的适配器实现。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from bluesky_pettingzoo.bluesky_adapter.commands import CommandFactory
from bluesky_pettingzoo.bluesky_adapter.lifecycle import EngineLifecycle
from bluesky_pettingzoo.bluesky_adapter.route import RouteInfo, RouteTracker
from bluesky_pettingzoo.bluesky_adapter.state_reader import StateReader
from bluesky_pettingzoo.core.geo import bearing_deg, latlon_to_local, local_to_latlon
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
class _Rec:
    spec: AircraftSpec
    route: RouteTracker
    info: RouteInfo
    target_hdg: float
    target_spd: float
    target_alt: float
    target_vs: float
    last: dict[str, float] = field(default_factory=dict)
    active: bool = True
    done: bool = False


class BlueSkyAdapter:
    """真实引擎适配层：单进程单实例，负责状态读取、指令下发与事件合成。"""

    def __init__(
        self,
        config: EngineConfig | None = None,
        dt_sim: float = 0.1,
        alt_floor: float = 1000.0,
        alt_ceiling: float = 12000.0,
    ) -> None:
        self.cfg = config or EngineConfig()
        self.dt_sim = float(dt_sim)
        self._lifecycle = EngineLifecycle()
        self._reader = StateReader(self.cfg.ref_lat, self.cfg.ref_lon)
        self._factory = CommandFactory(alt_floor=alt_floor, alt_ceiling=alt_ceiling)
        self._records: dict[str, _Rec] = {}
        self._order: list[str] = []
        self._sim_time = 0.0

    # ------------------------------------------------------------------ 生命周期
    def reset(self, seed: int | None = None) -> None:
        import bluesky as bs
        from bluesky.core import simtime

        self._lifecycle.ensure_initialized(self)
        bs.sim.reset()
        simtime.setdt(self.dt_sim)
        bs.sim.simdt = self.dt_sim
        self._records = {}
        self._order = []
        self._sim_time = 0.0

    def close(self) -> None:
        import bluesky as bs

        try:
            if bs.sim is not None:
                bs.sim.reset()
        finally:
            self._lifecycle.teardown(self)
            self._records = {}
            self._order = []

    # ------------------------------------------------------------------ 飞机构建
    def create_aircraft(self, spec: AircraftSpec) -> None:
        import bluesky as bs
        from bluesky.tools.aero import vtas2cas

        if spec.aircraft_id in self._records:
            raise ValueError(f"aircraft {spec.aircraft_id!r} already exists")
        x, y = latlon_to_local(spec.lat, spec.lon, self.cfg.ref_lat, self.cfg.ref_lon)
        route = RouteTracker(spec.waypoints, self.cfg, planned_speed=spec.cruise_speed or spec.gs)
        info = route.update(x, y, spec.alt, spec.gs)
        if spec.waypoints and len(spec.waypoints) >= 2:
            wp = spec.waypoints[1]
            wx, wy = latlon_to_local(wp.lat, wp.lon, self.cfg.ref_lat, self.cfg.ref_lon)
            hdg = bearing_deg(wx - x, wy - y)
        else:
            hdg = float(spec.hdg)
        target_alt = float(spec.cruise_alt or spec.alt)
        target_hdg = float(hdg % 360.0)
        target_spd = float(spec.gs)
        target_vs = float(spec.vs)
        cas = float(vtas2cas(np.asarray([spec.gs]), np.asarray([spec.alt]))[0])
        res = bs.traf.cre(
            spec.aircraft_id, "A320", spec.lat, spec.lon, target_hdg, spec.alt, cas
        )
        ok = res[0] if isinstance(res, tuple) else bool(res)
        if not ok:
            raise RuntimeError(f"BlueSky create aircraft failed: {res}")
        rec = _Rec(
            spec=spec,
            route=route,
            info=info,
            target_hdg=target_hdg,
            target_spd=target_spd,
            target_alt=target_alt,
            target_vs=target_vs,
            last={
                "x": x,
                "y": y,
                "alt": float(spec.alt),
                "gs": float(spec.gs),
                "hdg": target_hdg,
                "vs": float(spec.vs),
            },
        )
        self._records[spec.aircraft_id] = rec
        self._order.append(spec.aircraft_id)
        self._issue(rec)

    # ------------------------------------------------------------------ 指令下发
    def _engine_index(self, aircraft_id: str) -> int | None:
        import bluesky as bs

        try:
            return list(bs.traf.id).index(aircraft_id)
        except ValueError:
            return None

    def _issue(self, rec: _Rec) -> None:
        import bluesky as bs

        idx = self._engine_index(rec.spec.aircraft_id)
        if idx is None or rec.done:
            return
        cmd = self._factory.build(rec.target_hdg, rec.target_spd, rec.target_vs, rec.last["alt"])
        bs.traf.ap.selhdgcmd(idx, cmd.heading_deg)
        bs.traf.ap.selspdcmd(idx, cmd.cas_mps)
        bs.traf.selalt[idx] = cmd.altitude_cmd_m
        bs.traf.selvs[idx] = cmd.vs_mag_mps
        bs.traf.swvnav[idx] = False

    def apply_commands(self, batch: CommandBatch) -> None:
        for i, aid in enumerate(self._order):
            if i >= batch.n:
                break
            rec = self._records[aid]
            if rec.done:
                continue
            rec.target_hdg = float(batch.target_hdg[i] % 360.0)
            rec.target_spd = float(batch.target_spd[i])
            rec.target_vs = float(batch.target_vs[i])
            self._issue(rec)

    # ------------------------------------------------------------------ 推进与事件
    def advance(self, dt: float) -> list[Event]:
        import bluesky as bs

        if abs(dt - self.dt_sim) > 1e-9:
            raise ValueError(f"BlueSkyAdapter only supports dt={self.dt_sim}, got {dt}")
        bs.sim.step()
        self._sim_time = float(bs.sim.simt)
        events: list[Event] = []
        state = self._reader.read_all(self._order)
        for k, aid in enumerate(self._order):
            rec = self._records[aid]
            if rec.done:
                continue
            x, y = float(state["x"][k]), float(state["y"][k])
            alt, gs = float(state["alt"][k]), float(state["gs"][k])
            hdg, vs = float(state["hdg"][k]), float(state["vs"][k])
            rec.last = {"x": x, "y": y, "alt": alt, "gs": gs, "hdg": hdg, "vs": vs}
            rec.info = rec.route.update(x, y, alt, gs)
            if rec.info.completed:
                events.append(TaskCompleted(self._sim_time, aid))
                rec.done = True
                rec.active = False
                continue
            lat, lon = local_to_latlon(x, y, self.cfg.ref_lat, self.cfg.ref_lon)
            if not (
                self.cfg.lat_min <= lat <= self.cfg.lat_max
                and self.cfg.lon_min <= lon <= self.cfg.lon_max
                and self.cfg.alt_min <= alt <= self.cfg.alt_max
            ):
                events.append(AircraftLeft(self._sim_time, aid))
                rec.done = True
                rec.active = False
        active_ids = [aid for aid in self._order if not self._records[aid].done]
        collided: set[str] = set()
        for i, a in enumerate(active_ids):
            for b in active_ids[i + 1 :]:
                if a in collided or b in collided:
                    continue
                ra, rb = self._records[a], self._records[b]
                dh = math.hypot(ra.last["x"] - rb.last["x"], ra.last["y"] - rb.last["y"])
                dv = abs(ra.last["alt"] - rb.last["alt"])
                if dh < self.cfg.collision_horizontal and dv < self.cfg.collision_vertical:
                    events.append(CollisionDetected(self._sim_time, a))
                    events.append(CollisionDetected(self._sim_time, b))
                    collided.add(a)
                    collided.add(b)
        for aid in collided:
            self._records[aid].done = True
            self._records[aid].active = False
        return events

    # ------------------------------------------------------------------ 快照
    def snapshot(self) -> StateSnapshot:
        n = len(self._order)
        keys = (
            "x", "y", "alt", "gs", "hdg", "vs",
            "target_hdg", "target_spd", "target_alt", "target_vs",
            "wp_x", "wp_y", "wp_alt", "dist_to_goal", "progress",
            "planned_elapsed", "xtrack_error",
        )
        arr = {k: np.zeros(n, dtype=np.float64) for k in keys}
        active = np.zeros(n, dtype=bool)
        for i, aid in enumerate(self._order):
            rec = self._records[aid]
            for k in ("x", "y", "alt", "gs", "hdg", "vs"):
                arr[k][i] = rec.last[k]
            arr["target_hdg"][i] = rec.target_hdg
            arr["target_spd"][i] = rec.target_spd
            arr["target_alt"][i] = rec.target_alt
            arr["target_vs"][i] = rec.target_vs
            arr["wp_x"][i] = rec.info.wp_x
            arr["wp_y"][i] = rec.info.wp_y
            arr["wp_alt"][i] = rec.info.wp_alt
            arr["dist_to_goal"][i] = rec.info.dist_to_goal
            arr["progress"][i] = rec.info.progress
            arr["planned_elapsed"][i] = rec.info.planned_elapsed
            arr["xtrack_error"][i] = rec.info.xtrack_error
            active[i] = rec.active
        return StateSnapshot(sim_time=self._sim_time, ids=list(self._order), active=active, **arr)
