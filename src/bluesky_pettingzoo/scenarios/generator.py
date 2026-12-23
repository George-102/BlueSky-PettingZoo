"""场景生成器基类：校验、抖动生成与指纹。"""
from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from bluesky_pettingzoo.core.geo import latlon_to_local
from bluesky_pettingzoo.core.types import Waypoint
from bluesky_pettingzoo.scenarios.spec import (
    AirspaceBounds,
    FlightPlanSpec,
    ScenarioInstance,
    ScenarioSpec,
)


def _round_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _round_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_obj(v) for v in obj]
    return obj


def route_length(flight: FlightPlanSpec, bounds: AirspaceBounds) -> float:
    ref_lat, ref_lon = bounds.center
    pts = [latlon_to_local(w.lat, w.lon, ref_lat, ref_lon) for w in flight.waypoints]
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:], strict=False):
        total += math.hypot(b[0] - a[0], b[1] - a[1])
    return total


class ScenarioGenerator(ABC):
    def __init__(
        self,
        dt_sim: float = 0.1,
        decision_interval: float = 5.0,
        max_episode_time: float = 1200.0,
        pool_capacity: int = 100,
        bounds: AirspaceBounds | None = None,
    ) -> None:
        self.dt_sim = float(dt_sim)
        self.decision_interval = float(decision_interval)
        self.max_episode_time = float(max_episode_time)
        self.pool_capacity = int(pool_capacity)
        self.bounds = bounds or AirspaceBounds()

    # ------------------------------------------------------------------ 子类实现
    @abstractmethod
    def default_spec(self, seed: int, **overrides: Any) -> ScenarioSpec:
        """根据场景类型与覆盖参数构造基础 ScenarioSpec（未抖动）。"""

    # ------------------------------------------------------------------ 生成与校验
    def generate(self, spec: ScenarioSpec, *, jitter_scale: float = 1.0) -> ScenarioInstance:
        scale = float(jitter_scale)
        if scale < 0.0 or not math.isfinite(scale):
            raise ValueError(f"jitter_scale must be non-negative finite, got {jitter_scale!r}")
        rng = np.random.default_rng(spec.seed)
        flights: list[FlightPlanSpec] = []
        for _i, f in enumerate(spec.flights):
            if not spec.randomize:
                flights.append(f)
                continue
            if f.entry_time <= 1e-9:
                entry = 0.0
            else:
                u_entry = float(rng.uniform(-0.4, 0.4))
                entry = f.entry_time + u_entry * scale
                entry = max(self.dt_sim, round(entry / self.dt_sim) * self.dt_sim)
            u_speed = float(rng.uniform(-0.02, 0.02))
            speed = f.cruise_speed * float(1.0 + u_speed * scale)
            u_alt = float(rng.uniform(-10.0, 10.0))
            alt = f.cruise_alt + u_alt * scale
            # 位置抖动：绕空域中心小角度旋转航路
            ref_lat, ref_lon = spec.bounds.center
            u_ang = float(rng.uniform(-2.0, 2.0))
            ang = math.radians(u_ang * scale)
            wps: list[Waypoint] = []
            for wp in f.waypoints:
                lx, ly = latlon_to_local(wp.lat, wp.lon, ref_lat, ref_lon)
                rx = lx * math.cos(ang) - ly * math.sin(ang)
                ry = lx * math.sin(ang) + ly * math.cos(ang)
                from bluesky_pettingzoo.core.geo import local_to_latlon

                lat, lon = local_to_latlon(rx, ry, ref_lat, ref_lon)
                wps.append(Waypoint(lat=lat, lon=lon, alt=wp.alt + (alt - f.cruise_alt), speed=wp.speed))
            flights.append(
                FlightPlanSpec(
                    flight_id=f.flight_id,
                    entry_time=float(entry),
                    cruise_speed=float(speed),
                    cruise_alt=float(alt),
                    waypoints=wps,
                )
            )
        self.validate(spec, flights)
        fp = self.fingerprint(spec, flights)
        resolved = ScenarioSpec(
            name=spec.name,
            seed=spec.seed,
            n_aircraft=spec.n_aircraft,
            density=spec.density,
            difficulty=spec.difficulty,
            bounds=spec.bounds,
            flights=flights,
            randomize=spec.randomize,
        )
        return ScenarioInstance(spec=resolved, flights=flights, fingerprint=fp)

    def validate(self, spec: ScenarioSpec, flights: list[FlightPlanSpec] | None = None) -> None:
        flights = spec.flights if flights is None else flights
        if not flights:
            raise ValueError("scenario has no flights")
        if len(flights) != spec.n_aircraft:
            raise ValueError(
                f"n_aircraft ({spec.n_aircraft}) != len(flights) ({len(flights)})"
            )
        if len(flights) > self.pool_capacity:
            raise ValueError("n_aircraft exceeds id_pool_capacity")
        b = spec.bounds
        entries = [f.entry_time for f in flights]
        if min(entries) > 1e-9:
            raise ValueError("first flight entry_time must be 0")
        for f in flights:
            if f.entry_time < -1e-9:
                raise ValueError(f"flight {f.flight_id} entry_time must be non-negative")
            if f.entry_time >= self.max_episode_time:
                raise ValueError(f"flight {f.flight_id} entry_time must be < max_episode_time")
            ratio = f.entry_time / self.dt_sim
            if abs(ratio - round(ratio)) > 1e-6:
                raise ValueError(
                    f"flight {f.flight_id} entry_time must be a multiple of dt_sim"
                )
            if len(f.waypoints) < 2:
                raise ValueError(f"flight {f.flight_id} requires at least 2 waypoints")
            if f.cruise_speed <= 0:
                raise ValueError(f"flight {f.flight_id} cruise_speed must be positive")
            if not (b.alt_min <= f.cruise_alt <= b.alt_max):
                raise ValueError(f"flight {f.flight_id} cruise_alt outside airspace")
            for wp in f.waypoints:
                if not (b.lat_min - 0.2 <= wp.lat <= b.lat_max + 0.2):
                    raise ValueError(f"flight {f.flight_id} waypoint lat outside airspace")
                if not (b.lon_min - 0.3 <= wp.lon <= b.lon_max + 0.3):
                    raise ValueError(f"flight {f.flight_id} waypoint lon outside airspace")
                if not (b.alt_min <= wp.alt <= b.alt_max):
                    raise ValueError(f"flight {f.flight_id} waypoint alt outside airspace")
            dur = route_length(f, b) / f.cruise_speed
            if f.entry_time + dur > self.max_episode_time + 1e-9:
                raise ValueError(
                    f"flight {f.flight_id} estimated end exceeds max_episode_time"
                )
        # 连续活动保证：任意决策时刻至少有一个航班在空域内
        spans = []
        for f in flights:
            dur = route_length(f, b) / f.cruise_speed
            spans.append((f.entry_time, f.entry_time + dur))
        last_end = max(e for _, e in spans)
        t = 0.0
        while t <= last_end + 1e-9:
            if not any(s <= t + 1e-9 <= e + 1e-9 for s, e in spans):
                raise ValueError(
                    f"scenario has a gap with no active agents at t={t:.3f}s"
                )
            t += self.decision_interval

    def fingerprint(self, spec: ScenarioSpec, flights: list[FlightPlanSpec] | None = None) -> str:
        flights = spec.flights if flights is None else flights
        payload = {
            "name": spec.name,
            "seed": int(spec.seed),
            "n_aircraft": int(spec.n_aircraft),
            "density": spec.density,
            "difficulty": spec.difficulty,
            "bounds": spec.bounds.__dict__,
            "randomize": bool(spec.randomize),
            "flights": [f.to_dict() for f in flights],
        }
        canonical = json.dumps(_round_obj(payload), sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
