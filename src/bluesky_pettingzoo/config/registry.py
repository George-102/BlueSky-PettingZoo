"""组件注册表：按配置装配观测、动作、奖励、终止与引擎实现。"""
from __future__ import annotations

from typing import Any

from bluesky_pettingzoo.actions.limits import PerformanceLimits
from bluesky_pettingzoo.actions.translator import DeltaActionTranslator
from bluesky_pettingzoo.bluesky_adapter.fake_engine import FakeEngine
from bluesky_pettingzoo.config.config import EnvConfig
from bluesky_pettingzoo.core.types import EngineAdapter, EngineConfig
from bluesky_pettingzoo.observations.builder import KnnObservationBuilder
from bluesky_pettingzoo.rewards.system import WeightedRewardSystem
from bluesky_pettingzoo.rewards.terms import (
    EfficiencyTerm,
    ManeuverTerm,
    ProgressTerm,
    SafetyTerm,
    TerminalTerm,
)
from bluesky_pettingzoo.termination.manager import RuleTerminationManager


def engine_config_from(cfg: EnvConfig) -> EngineConfig:
    air = cfg.airspace
    term = cfg.termination
    return EngineConfig(
        ref_lat=float(air["ref_lat"]),
        ref_lon=float(air["ref_lon"]),
        lat_min=float(air["lat_min"]),
        lat_max=float(air["lat_max"]),
        lon_min=float(air["lon_min"]),
        lon_max=float(air["lon_max"]),
        alt_min=float(air["alt_min"]),
        alt_max=float(air["alt_max"]),
        collision_horizontal=float(term["collision_horizontal"]),
        collision_vertical=float(term["collision_vertical"]),
    )


class ComponentRegistry:
    def __init__(self, config: EnvConfig) -> None:
        self.config = config

    def build_observation(self) -> KnnObservationBuilder:
        o = self.config.observation
        return KnnObservationBuilder(
            k=int(o["k"]),
            obs_range=float(o["observation_range"]),
            horizon=float(o["horizon"]),
            sep_horizontal=float(o["sep_horizontal"]),
            criterion=str(o.get("criterion", "risk")),
            scales=o.get("normalize_scales"),
        )

    def build_action_translator(self) -> DeltaActionTranslator:
        a = self.config.action
        limits = PerformanceLimits.from_dict(a["limits"])
        return DeltaActionTranslator(
            heading_delta=a["heading_delta"],
            speed_delta=a["speed_delta"],
            vs_delta=a["vs_delta"],
            limits=limits,
        )

    def build_reward_system(self) -> WeightedRewardSystem:
        r = self.config.reward
        terms: dict[str, Any] = {
            "safety": SafetyTerm(**r["safety"]),
            "efficiency": EfficiencyTerm(**r["efficiency"]),
            "progress": ProgressTerm(**r["progress"]),
            "maneuver": ManeuverTerm(**r["maneuver"]),
            "terminal": TerminalTerm(**r["terminal"]),
        }
        return WeightedRewardSystem(terms=terms, weights=r["weights"], lam=float(r["lambda"]))

    def build_termination_manager(self) -> RuleTerminationManager:
        t = self.config.termination
        return RuleTerminationManager(
            sep_horizontal=float(t["sep_horizontal"]),
            sep_vertical=float(t["sep_vertical"]),
            los_tolerance=float(t["los_tolerance"]),
            task_timeout=float(t["task_timeout"]),
            max_episode_time=float(t["max_episode_time"]),
            decision_interval=float(self.config.simulation["decision_interval"]),
        )

    def build_engine(self, engine: str | EngineAdapter = "fake") -> EngineAdapter:
        if not isinstance(engine, str):
            return engine
        ecfg = engine_config_from(self.config)
        dt_sim = float(self.config.simulation["dt_sim"])
        limits = self.config.action["limits"]
        if engine == "fake":
            return FakeEngine(
                config=ecfg,
                dt_sim=dt_sim,
                turn_rate=float(limits["turn_rate"]),
            )
        if engine in ("bluesky", "real"):
            from bluesky_pettingzoo.bluesky_adapter.adapter import BlueSkyAdapter

            return BlueSkyAdapter(
                config=ecfg,
                dt_sim=dt_sim,
                alt_floor=float(limits["alt_floor"]),
                alt_ceiling=float(limits["alt_ceiling"]),
            )
        raise ValueError(f"unknown engine {engine!r}; expected 'fake' or 'bluesky'")
