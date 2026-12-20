"""三类基础场景：Crossing / Merging / Dense。"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from bluesky_pettingzoo.core.geo import local_to_latlon
from bluesky_pettingzoo.core.types import Waypoint
from bluesky_pettingzoo.scenarios.generator import ScenarioGenerator
from bluesky_pettingzoo.scenarios.spec import FlightPlanSpec, ScenarioSpec


def _wp(x: float, y: float, ref_lat: float, ref_lon: float, alt: float, speed: float) -> Waypoint:
    lat, lon = local_to_latlon(x, y, ref_lat, ref_lon)
    return Waypoint(lat=lat, lon=lon, alt=float(alt), speed=float(speed))


class CrossingScenario(ScenarioGenerator):
    """多架飞机从不同方向穿越中心区域，全部在 t=0 进入。"""

    def default_spec(self, seed: int, **overrides: Any) -> ScenarioSpec:
        n = int(overrides.get("n_aircraft", 4))
        density = str(overrides.get("density", "medium"))
        difficulty = str(overrides.get("difficulty", "easy"))
        bounds = overrides.get("bounds", self.bounds)
        rng = np.random.default_rng(seed)
        ref_lat, ref_lon = bounds.center
        radius = 20000.0
        alt = 10000.0
        speed = 220.0
        jitter = {"easy": 6.0, "medium": 12.0, "hard": 20.0}.get(difficulty, 6.0)
        flights: list[FlightPlanSpec] = []
        for i in range(n):
            ang = 360.0 * i / n + float(rng.uniform(-jitter, jitter))
            rad = math.radians(ang)
            dx, dy = math.sin(rad), math.cos(rad)
            wps = [
                _wp(-dx * radius, -dy * radius, ref_lat, ref_lon, alt, speed),
                _wp(dx * radius, dy * radius, ref_lat, ref_lon, alt, speed),
            ]
            flights.append(
                FlightPlanSpec(
                    flight_id=f"AC{i:03d}",
                    entry_time=0.0,
                    cruise_speed=speed,
                    cruise_alt=alt,
                    waypoints=wps,
                )
            )
        return ScenarioSpec("crossing", int(seed), n, density, difficulty, bounds, flights, True)


class MergingScenario(ScenarioGenerator):
    """多架飞机从不同方向汇入同一航路点，随后沿共同航路飞行。"""

    def default_spec(self, seed: int, **overrides: Any) -> ScenarioSpec:
        n = int(overrides.get("n_aircraft", 4))
        density = str(overrides.get("density", "medium"))
        difficulty = str(overrides.get("difficulty", "easy"))
        bounds = overrides.get("bounds", self.bounds)
        rng = np.random.default_rng(seed)
        ref_lat, ref_lon = bounds.center
        radius = 20000.0
        alt = 10000.0
        spacing = {"easy": 10.0, "medium": 8.0, "hard": 6.0}.get(difficulty, 10.0)
        flights: list[FlightPlanSpec] = []
        for i in range(n):
            frac = 0.0 if n == 1 else (i / (n - 1)) * 2.0 - 1.0  # [-1, 1]
            theta = math.radians(frac * 55.0 + float(rng.uniform(-3.0, 3.0)))
            sx, sy = -radius * math.cos(theta), radius * math.sin(theta)
            speed = 210.0 + 4.0 * i
            wps = [
                _wp(sx, sy, ref_lat, ref_lon, alt, speed),
                _wp(0.0, 0.0, ref_lat, ref_lon, alt, speed),
                _wp(15000.0, 0.0, ref_lat, ref_lon, alt, speed),
            ]
            entry = round((i * spacing) / self.dt_sim) * self.dt_sim
            flights.append(
                FlightPlanSpec(
                    flight_id=f"AC{i:03d}",
                    entry_time=float(entry),
                    cruise_speed=speed,
                    cruise_alt=alt,
                    waypoints=wps,
                )
            )
        return ScenarioSpec("merging", int(seed), n, density, difficulty, bounds, flights, True)


class DenseScenario(ScenarioGenerator):
    """高密度空域：随机弦向航路、动态进入与离开。"""

    def default_spec(self, seed: int, **overrides: Any) -> ScenarioSpec:
        n = int(overrides.get("n_aircraft", 10))
        density = str(overrides.get("density", "high"))
        difficulty = str(overrides.get("difficulty", "medium"))
        bounds = overrides.get("bounds", self.bounds)
        rng = np.random.default_rng(seed)
        ref_lat, ref_lon = bounds.center
        radius = 20000.0
        spacing = 2.0 * self.decision_interval
        flights: list[FlightPlanSpec] = []
        for i in range(n):
            ang = float(rng.uniform(0.0, 360.0))
            rad = math.radians(ang)
            dx, dy = math.sin(rad), math.cos(rad)
            px, py = dy, -dx
            offset = float(rng.uniform(-3000.0, 3000.0))
            sx, sy = -dx * radius + px * offset, -dy * radius + py * offset
            ex, ey = dx * radius + px * offset, dy * radius + py * offset
            alt = 9000.0 + (i % 5) * 400.0
            speed = 200.0 + float(rng.uniform(0.0, 40.0))
            wps = [
                _wp(sx, sy, ref_lat, ref_lon, alt, speed),
                _wp(ex, ey, ref_lat, ref_lon, alt, speed),
            ]
            entry = round((i * spacing) / self.dt_sim) * self.dt_sim
            flights.append(
                FlightPlanSpec(
                    flight_id=f"AC{i:03d}",
                    entry_time=float(entry),
                    cruise_speed=speed,
                    cruise_alt=alt,
                    waypoints=wps,
                )
            )
        return ScenarioSpec("dense", int(seed), n, density, difficulty, bounds, flights, True)
