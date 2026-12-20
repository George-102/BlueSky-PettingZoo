"""确定性重放：场景 + 动作序列 -> 重建 episode。"""
from __future__ import annotations

from typing import Any

import numpy as np

from bluesky_pettingzoo.config.config import EnvConfig
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.core.types import EpisodeRecord
from bluesky_pettingzoo.scenarios.spec import ScenarioInstance


class Replayer:
    def __init__(
        self,
        config: EnvConfig | dict[str, Any] | None = None,
        engine: str = "fake",
        recorder: Any | None = None,
    ) -> None:
        self.config = config
        self.engine = engine
        self.recorder = recorder

    def replay(self, scenario: ScenarioInstance, action_log: list[dict[str, Any]]) -> EpisodeRecord:
        env = BlueSkyParallelEnv(
            config=self.config,
            engine=self.engine,
            scenario=scenario.spec.name,
            recorder=self.recorder,
        )
        try:
            env.reset(
                seed=scenario.spec.seed,
                options={
                    "scenario": scenario.spec.name,
                    "density": scenario.spec.density,
                    "difficulty": scenario.spec.difficulty,
                },
            )
            if env.scenario_fingerprint != scenario.fingerprint:
                raise ValueError(
                    f"scenario fingerprint mismatch: rebuilt {env.scenario_fingerprint} "
                    f"!= expected {scenario.fingerprint}"
                )
            xs: list[np.ndarray] = []
            ys: list[np.ndarray] = []
            times: list[float] = []
            returns: dict[str, float] = {}
            for entry in action_log:
                if not env.agents:
                    break
                actions = {
                    aid: np.asarray(vals, dtype=np.int64)
                    for aid, vals in entry["actions"].items()
                    if aid in env.agents
                }
                obs, rewards, term, trunc, infos = env.step(actions)
                for aid, r in rewards.items():
                    returns[aid] = returns.get(aid, 0.0) + float(r)
                snap = env.last_snapshot()
                xs.append(snap.x.copy())
                ys.append(snap.y.copy())
                times.append(float(snap.sim_time))
            return EpisodeRecord(
                episode_id=0,
                seed=scenario.spec.seed,
                scenario_fingerprint=env.scenario_fingerprint,
                steps=env.step_count,
                metrics={
                    "sim_time": float(env.sim_time),
                    "returns": returns,
                    "trajectory": {
                        "t": np.asarray(times, dtype=np.float64),
                        "x": np.asarray(xs, dtype=np.float64),
                        "y": np.asarray(ys, dtype=np.float64),
                    },
                },
                action_log=list(action_log),
            )
        finally:
            env.close()
