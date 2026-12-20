"""Evaluator：固定种子集上的评估与跨种子聚合。"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from bluesky_pettingzoo.config.config import EnvConfig
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.core.types import EpisodeRecord
from bluesky_pettingzoo.evaluation.metrics import MetricsAggregator
from bluesky_pettingzoo.evaluation.safety import SafetyMonitor


class Evaluator:
    def __init__(
        self,
        config: EnvConfig | dict[str, Any] | None = None,
        engine: str = "fake",
        seeds: list[int] | None = None,
        recorder: Any | None = None,
    ) -> None:
        self.config = config
        self.engine = engine
        self.seeds = list(seeds) if seeds is not None else [0, 1, 2]
        self.recorder = recorder

    def run(self, env: BlueSkyParallelEnv | None = None, policy: Any = None) -> list[EpisodeRecord]:
        own_env = env is None
        if env is None:
            env = BlueSkyParallelEnv(config=self.config, engine=self.engine, recorder=self.recorder)
        records: list[EpisodeRecord] = []
        try:
            for seed in self.seeds:
                records.append(self._run_episode(env, policy, seed))
        finally:
            if own_env:
                env.close()
        return records

    def _run_episode(self, env: BlueSkyParallelEnv, policy: Any, seed: int) -> EpisodeRecord:
        cfg = env.config
        term_cfg = cfg.termination
        dt = float(cfg.simulation["decision_interval"])
        monitor = SafetyMonitor(
            sep_horizontal=float(term_cfg["sep_horizontal"]),
            sep_vertical=float(term_cfg["sep_vertical"]),
            col_horizontal=float(term_cfg["collision_horizontal"]),
            col_vertical=float(term_cfg["collision_vertical"]),
        )
        if self.recorder is not None and hasattr(self.recorder, "reset"):
            self.recorder.reset()
        obs, infos = env.reset(seed=seed)
        monitor.update(env.last_snapshot())
        wall_start = time.perf_counter()
        returns: dict[str, float] = {}
        flight_steps: dict[str, int] = {}
        completed: set[str] = set()
        maneuvers: dict[str, int] = {}
        prev_actions: dict[str, tuple[int, int, int]] = {}
        heading_dev: list[float] = []
        agent_steps = 0
        steps = 0
        while env.agents:
            actions = {}
            for aid in env.agents:
                actions[aid] = policy.act(obs[aid], infos[aid]["action_mask"])
                act_arr = np.asarray(actions[aid]).reshape(-1)
                act_t = (int(act_arr[0]), int(act_arr[1]), int(act_arr[2]))
                if act_t != prev_actions.get(aid, (2, 1, 1)):
                    maneuvers[aid] = maneuvers.get(aid, 0) + 1
                prev_actions[aid] = act_t
                heading_dev.append(abs(float(obs[aid]["own"][8]) * 180.0))
                agent_steps += 1
            obs, rewards, terminations, truncations, infos = env.step(actions)
            steps += 1
            snap = env.last_snapshot()
            monitor.update(snap)
            for aid, r in rewards.items():
                returns[aid] = returns.get(aid, 0.0) + float(r)
            for aid in env.agents:
                flight_steps[aid] = flight_steps.get(aid, 0) + 1
            for aid, _reason in infos.items():
                if infos[aid].get("termination_reason") == "COMPLETED":
                    completed.add(aid)
                if terminations.get(aid) or truncations.get(aid):
                    # 终止当步也计入飞行时间
                    if aid not in flight_steps:
                        flight_steps[aid] = 0
        wall = max(time.perf_counter() - wall_start, 1e-9)
        summary = monitor.summary()
        n_possible = max(1, len(env.possible_agents))
        completed_agents = [a for a in env.possible_agents if a in completed]
        avg_flight_time = (
            float(np.mean([flight_steps.get(a, 0) * dt for a in completed_agents]))
            if completed_agents
            else 0.0
        )
        total_return = float(sum(returns.values()))
        metrics: dict[str, Any] = {
            "collision_count": float(summary["collision_count"]),
            "los_count": float(summary["los_count"]),
            "conflict_rate": float(summary["conflict_rate"]),
            "min_separation_h": float(summary["min_separation_h"])
            if np.isfinite(summary["min_separation_h"])
            else float(cfg.airspace["lat_max"]) * 0.0 + 1e9,
            "min_separation_v": float(summary["min_separation_v"])
            if np.isfinite(summary["min_separation_v"])
            else 1e9,
            "task_completion_rate": len(completed_agents) / n_possible,
            "avg_flight_time": avg_flight_time,
            "episode_return": total_return,
            "mean_agent_return": total_return / n_possible,
            "maneuvers": float(sum(maneuvers.values())),
            "maneuvers_per_agent": float(sum(maneuvers.values())) / n_possible,
            "heading_deviation": float(np.mean(heading_dev)) if heading_dev else 0.0,
            "control_smoothness": 1.0 - float(sum(maneuvers.values())) / max(1, agent_steps),
            "steps": float(steps),
            "sim_time": float(env.sim_time),
            "wall_time": float(wall),
            "env_steps_per_sec": float(steps) / wall,
        }
        return EpisodeRecord(
            episode_id=seed,
            seed=seed,
            scenario_fingerprint=env.scenario_fingerprint,
            steps=steps,
            metrics=metrics,
            action_log=[],
        )

    def aggregate(self, records: list[EpisodeRecord]) -> dict[str, dict[str, float]]:
        keys: list[str] = []
        for rec in records:
            for k in rec.metrics:
                if k not in keys:
                    keys.append(k)
        out: dict[str, dict[str, float]] = {}
        for k in keys:
            vals = [float(r.metrics[k]) for r in records if k in r.metrics]
            if not vals:
                continue
            mean, std = MetricsAggregator.mean_std(vals)
            out[k] = {"mean": mean, "std": std, "n": float(len(vals))}
        return out
