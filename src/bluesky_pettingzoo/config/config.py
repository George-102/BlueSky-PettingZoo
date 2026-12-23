"""配置：默认值、schema 校验与加载。"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "simulation": {
        "dt_sim": 0.1,
        "decision_interval": 5.0,
        "max_episode_time": 1200.0,
        "id_pool_capacity": 100,
    },
    "airspace": {
        "ref_lat": 52.0,
        "ref_lon": 4.0,
        "lat_min": 51.0,
        "lat_max": 53.0,
        "lon_min": 2.8,
        "lon_max": 5.2,
        "alt_min": 1000.0,
        "alt_max": 12000.0,
    },
    "observation": {
        "k": 5,
        "observation_range": 40000.0,
        "horizon": 300.0,
        "sep_horizontal": 9260.0,
        "sep_vertical": 305.0,
        "criterion": "risk",
        "normalize_scales": {
            "x": 40000.0,
            "y": 40000.0,
            "alt": 12000.0,
            "gs": 300.0,
            "vs": 15.0,
            "dist": 40000.0,
            "angle": 180.0,
            "spd_err": 100.0,
            "alt_err": 1000.0,
            "rel_pos": 40000.0,
            "rel_alt": 2000.0,
            "rel_vel": 100.0,
        },
    },
    "action": {
        "heading_delta": [-20.0, -5.0, 0.0, 5.0, 20.0],
        "speed_delta": [-10.0, 0.0, 10.0],
        "vs_delta": [-7.5, 0.0, 7.5],
        "limits": {
            "v_min": 120.0,
            "v_max": 260.0,
            "alt_floor": 1000.0,
            "alt_ceiling": 12000.0,
            "vs_min": -15.0,
            "vs_max": 15.0,
            "turn_rate": 3.0,
        },
    },
    "reward": {
        "lambda": 0.0,
        "weights": {
            "safety": 1.0,
            "efficiency": 1.0,
            "progress": 1.0,
            "maneuver": 1.0,
            "terminal": 1.0,
        },
        "safety": {
            "d_sep_h": 9260.0,
            "d_sep_v": 305.0,
            "alpha": 0.05,
            "c_collision": 100.0,
        },
        "efficiency": {"scale_delay": 300.0, "scale_xtrack": 100000.0},
        "progress": {"d_max": 20000.0, "gamma": 0.99},
        "maneuver": {"beta": 0.05},
        "terminal": {"r_goal": 50.0},
    },
    "termination": {
        "sep_horizontal": 9260.0,
        "sep_vertical": 305.0,
        "collision_horizontal": 926.0,
        "collision_vertical": 61.0,
        "los_tolerance": 3.0,
        "task_timeout": 900.0,
        "max_episode_time": 1200.0,
    },
    "scenario": {
        "name": "crossing",
        "seed": 0,
        "n_aircraft": 4,
        "density": "medium",
        "difficulty": "easy",
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass
class EnvConfig:
    """配置快照；各节以 dict 保存，按子系统解析为类型化配置对象。"""

    simulation: dict[str, Any] = field(default_factory=dict)
    airspace: dict[str, Any] = field(default_factory=dict)
    observation: dict[str, Any] = field(default_factory=dict)
    action: dict[str, Any] = field(default_factory=dict)
    reward: dict[str, Any] = field(default_factory=dict)
    termination: dict[str, Any] = field(default_factory=dict)
    scenario: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None = None) -> EnvConfig:
        merged = deep_merge(DEFAULT_CONFIG, raw or {})
        return cls(**{k: merged[k] for k in cls.__dataclass_fields__})

    def to_dict(self) -> dict[str, Any]:
        return {k: copy.deepcopy(getattr(self, k)) for k in self.__dataclass_fields__}

    def with_overrides(self, overrides: dict[str, Any] | None) -> EnvConfig:
        if not overrides:
            return self
        return EnvConfig.from_dict(deep_merge(self.to_dict(), overrides))


class ConfigSchema:
    """配置校验：单位、整数倍关系、上下界与场景参数合法性。"""

    @staticmethod
    def apply_defaults(config: dict[str, Any] | None) -> EnvConfig:
        return EnvConfig.from_dict(config)

    @staticmethod
    def validate(config: dict[str, Any] | EnvConfig) -> None:
        cfg = config.to_dict() if isinstance(config, EnvConfig) else EnvConfig.from_dict(config).to_dict()
        sim = cfg["simulation"]
        dt = float(sim["dt_sim"])
        di = float(sim["decision_interval"])
        if dt <= 0 or di <= 0:
            raise ValueError("dt_sim and decision_interval must be positive")
        ratio = di / dt
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(
                f"decision_interval / dt_sim must be an integer, got {di}/{dt}"
            )
        if int(sim["id_pool_capacity"]) <= 0:
            raise ValueError("id_pool_capacity must be positive")

        jitter_scale = float(cfg["scenario"].get("jitter_scale", 1.0))
        if jitter_scale < 0 or jitter_scale != jitter_scale or jitter_scale == float("inf"):
            raise ValueError("scenario.jitter_scale must be non-negative and finite")

        obs = cfg["observation"]
        if int(obs["k"]) <= 0:
            raise ValueError("observation.k must be positive")
        if float(obs["observation_range"]) <= 0:
            raise ValueError("observation_range must be positive")
        if float(obs["sep_horizontal"]) <= 0 or float(obs["sep_vertical"]) <= 0:
            raise ValueError("separation thresholds must be positive")

        act = cfg["action"]
        lim = act["limits"]
        if not (0 < lim["v_min"] < lim["v_max"]):
            raise ValueError("action limits require 0 < v_min < v_max")
        if not (lim["alt_floor"] < lim["alt_ceiling"]):
            raise ValueError("action limits require alt_floor < alt_ceiling")
        if len(act["heading_delta"]) != 5 or len(act["speed_delta"]) != 3 or len(act["vs_delta"]) != 3:
            raise ValueError("action deltas must match MultiDiscrete([5,3,3])")

        rew = cfg["reward"]
        if not (0.0 <= float(rew["lambda"]) <= 1.0):
            raise ValueError("reward.lambda must be in [0, 1]")
        for name in ("safety", "efficiency", "progress", "maneuver", "terminal"):
            if name not in rew["weights"]:
                raise ValueError(f"reward weight missing: {name}")

        term = cfg["termination"]
        if float(term["los_tolerance"]) < 0:
            raise ValueError("los_tolerance must be non-negative")
        if float(term["task_timeout"]) <= 0 or float(term["max_episode_time"]) <= 0:
            raise ValueError("timeouts must be positive")

        air = cfg["airspace"]
        if not (air["lat_min"] < air["lat_max"] and air["lon_min"] < air["lon_max"]):
            raise ValueError("invalid airspace bounds")
        if not (air["alt_min"] < air["alt_max"]):
            raise ValueError("invalid altitude bounds")
        if not (air["lat_min"] <= air["ref_lat"] <= air["lat_max"]):
            raise ValueError("ref_lat outside airspace bounds")
        if not (air["lon_min"] <= air["ref_lon"] <= air["lon_max"]):
            raise ValueError("ref_lon outside airspace bounds")

        scen = cfg["scenario"]
        if int(scen["n_aircraft"]) <= 0:
            raise ValueError("scenario.n_aircraft must be positive")
        if int(scen["n_aircraft"]) > int(sim["id_pool_capacity"]):
            raise ValueError("n_aircraft exceeds id_pool_capacity")


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> EnvConfig:
    raw: dict[str, Any] = {}
    if path is not None:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("config file must contain a mapping")
        raw = data
    if overrides:
        raw = deep_merge(raw, overrides)
    cfg = EnvConfig.from_dict(raw)
    ConfigSchema.validate(cfg)
    return cfg
