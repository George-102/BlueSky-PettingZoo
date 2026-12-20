"""场景规格数据结构（ScenarioSpec / FlightPlanSpec / ScenarioInstance）。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from bluesky_pettingzoo.core.types import Waypoint


@dataclass
class AirspaceBounds:
    lat_min: float = 51.0
    lat_max: float = 53.0
    lon_min: float = 2.8
    lon_max: float = 5.2
    alt_min: float = 1000.0
    alt_max: float = 12000.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AirspaceBounds:
        return cls(**{k: float(d[k]) for k in cls.__dataclass_fields__ if k in d})

    @property
    def center(self) -> tuple[float, float]:
        return (self.lat_min + self.lat_max) / 2.0, (self.lon_min + self.lon_max) / 2.0


@dataclass
class FlightPlanSpec:
    flight_id: str
    entry_time: float
    cruise_speed: float
    cruise_alt: float
    waypoints: list[Waypoint] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "flight_id": self.flight_id,
            "entry_time": float(self.entry_time),
            "cruise_speed": float(self.cruise_speed),
            "cruise_alt": float(self.cruise_alt),
            "waypoints": [asdict(w) for w in self.waypoints],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FlightPlanSpec:
        wps = [Waypoint(**w) for w in d.get("waypoints", [])]
        return cls(
            flight_id=str(d["flight_id"]),
            entry_time=float(d["entry_time"]),
            cruise_speed=float(d["cruise_speed"]),
            cruise_alt=float(d["cruise_alt"]),
            waypoints=wps,
        )


@dataclass
class ScenarioSpec:
    name: str
    seed: int
    n_aircraft: int
    density: str
    difficulty: str
    bounds: AirspaceBounds
    flights: list[FlightPlanSpec] = field(default_factory=list)
    randomize: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seed": int(self.seed),
            "n_aircraft": int(self.n_aircraft),
            "density": self.density,
            "difficulty": self.difficulty,
            "bounds": asdict(self.bounds),
            "randomize": bool(self.randomize),
            "flights": [f.to_dict() for f in self.flights],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ScenarioSpec:
        return cls(
            name=str(d["name"]),
            seed=int(d["seed"]),
            n_aircraft=int(d["n_aircraft"]),
            density=str(d.get("density", "medium")),
            difficulty=str(d.get("difficulty", "easy")),
            bounds=AirspaceBounds.from_dict(d["bounds"]),
            flights=[FlightPlanSpec.from_dict(f) for f in d.get("flights", [])],
            randomize=bool(d.get("randomize", True)),
        )

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ScenarioSpec:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("scenario yaml must contain a mapping")
        return cls.from_dict(data)


@dataclass
class ScenarioInstance:
    spec: ScenarioSpec
    flights: list[FlightPlanSpec]
    fingerprint: str
