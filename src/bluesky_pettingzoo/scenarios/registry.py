"""场景注册表：按名字装配场景生成器并产出 ScenarioInstance。"""
from __future__ import annotations

from typing import Any

from bluesky_pettingzoo.config.config import EnvConfig
from bluesky_pettingzoo.scenarios.builtin import (
    CrossingScenario,
    DenseScenario,
    MergingScenario,
)
from bluesky_pettingzoo.scenarios.generator import ScenarioGenerator
from bluesky_pettingzoo.scenarios.spec import AirspaceBounds, ScenarioInstance


class ScenarioRegistry:
    def __init__(
        self,
        config: EnvConfig | None = None,
        generators: list[ScenarioGenerator] | None = None,
    ) -> None:
        cfg = config or EnvConfig.from_dict()
        sim = cfg.simulation
        self.dt_sim = float(sim["dt_sim"])
        self.decision_interval = float(sim["decision_interval"])
        self.max_episode_time = float(sim["max_episode_time"])
        self.pool_capacity = int(sim["id_pool_capacity"])
        self.bounds = AirspaceBounds.from_dict(cfg.airspace)
        self._generators: dict[str, ScenarioGenerator] = {}
        if generators is None:
            generators = [
                CrossingScenario(
                    dt_sim=self.dt_sim,
                    decision_interval=self.decision_interval,
                    max_episode_time=self.max_episode_time,
                    pool_capacity=self.pool_capacity,
                    bounds=self.bounds,
                ),
                MergingScenario(
                    dt_sim=self.dt_sim,
                    decision_interval=self.decision_interval,
                    max_episode_time=self.max_episode_time,
                    pool_capacity=self.pool_capacity,
                    bounds=self.bounds,
                ),
                DenseScenario(
                    dt_sim=self.dt_sim,
                    decision_interval=self.decision_interval,
                    max_episode_time=self.max_episode_time,
                    pool_capacity=self.pool_capacity,
                    bounds=self.bounds,
                ),
            ]
        for gen in generators:
            self.register(gen.default_spec(0).name, gen)

    def register(self, name: str, generator: ScenarioGenerator) -> None:
        self._generators[name] = generator

    def list_scenarios(self) -> list[str]:
        return sorted(self._generators.keys())

    def build(self, name: str, seed: int, **overrides: Any) -> ScenarioInstance:
        if name not in self._generators:
            raise KeyError(f"unknown scenario {name!r}; available: {self.list_scenarios()}")
        gen = self._generators[name]
        jitter_scale = float(overrides.pop("jitter_scale", 1.0))
        spec = gen.default_spec(int(seed), **overrides)
        return gen.generate(spec, jitter_scale=jitter_scale)

    def fingerprint(self, instance: ScenarioInstance) -> str:
        return instance.fingerprint
