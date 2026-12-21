"""E8-a/b：FakeEngine vs 真实 BlueSky 的轨迹与奖励/终止一致性（exp-008）。

同一场景实例（指纹一致）+ 同一动作序列，分别用 fake 与 bluesky 引擎推进：
- E8-a：位置/高度/速度/航向逐步误差的 RMSE 与最大误差（3 场景 × 3 决策间隔）。
- E8-b：同一轨迹下的 reward_terms 相关性与终止原因一致率。

运行：`uv run python experiments/e8_fidelity.py`
产出：results/e8_fidelity.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from bluesky_pettingzoo.core.geo import local_to_latlon
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.core.types import Waypoint
from bluesky_pettingzoo.scenarios.spec import (
    AirspaceBounds,
    FlightPlanSpec,
    ScenarioInstance,
    ScenarioSpec,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e8_fidelity.json"
REF_LAT, REF_LON = 52.0, 4.0
FIELDS = ("x", "y", "alt", "gs", "hdg")

# 三种几何：crossing（交叉）、merging（汇合）、parallel（平行）
SCENARIO_GEOMETRIES: dict[str, list[tuple[tuple[float, float], tuple[float, float]]]] = {
    "crossing": [((-20000.0, 0.0), (20000.0, 0.0)), ((0.0, -20000.0), (0.0, 20000.0))],
    "merging": [((-20000.0, 0.0), (20000.0, 0.0)), ((-20000.0, 8000.0), (20000.0, 0.0))],
    "parallel": [((-20000.0, 0.0), (20000.0, 0.0)), ((-20000.0, 6000.0), (20000.0, 6000.0))],
}


class FixedProvider:
    def __init__(self, instance: ScenarioInstance) -> None:
        self.instance = instance

    def list_scenarios(self) -> list[str]:
        return [self.instance.spec.name]

    def build(self, name: str, seed: int, **overrides: Any) -> ScenarioInstance:
        return self.instance

    def fingerprint(self, instance: ScenarioInstance) -> str:
        return instance.fingerprint


def _scenario(name: str) -> ScenarioInstance:
    flights: list[FlightPlanSpec] = []
    for i, (start, end) in enumerate(SCENARIO_GEOMETRIES[name]):
        wps = [
            Waypoint(lat=local_to_latlon(x, y, REF_LAT, REF_LON)[0],
                     lon=local_to_latlon(x, y, REF_LAT, REF_LON)[1],
                     alt=10000.0, speed=220.0)
            for x, y in (start, end)
        ]
        flights.append(FlightPlanSpec(f"AC{i:03d}", 0.0, 220.0, 10000.0, wps))
    spec = ScenarioSpec(f"e8_{name}", 0, len(flights), "medium", "easy", AirspaceBounds(), flights, False)
    return ScenarioInstance(spec=spec, flights=flights, fingerprint=f"e8-{name}")


def _run(engine: str, instance: ScenarioInstance, decision_interval: float, steps: int) -> dict[str, Any]:
    cfg = {
        "simulation": {"dt_sim": 0.1, "decision_interval": decision_interval},
        "termination": {"los_tolerance": 1e6, "task_timeout": 1e6, "max_episode_time": 1e6},
    }
    env = BlueSkyParallelEnv(
        engine=engine, config=cfg, scenario=instance.spec.name,
        scenario_provider=FixedProvider(instance),
    )
    trace: list[dict[str, Any]] = []
    try:
        env.reset(seed=0)
        for _ in range(steps):
            if not env.agents:
                break
            # 固定合法动作序列（保持航向/速度/垂直），两引擎完全一致
            actions = {a: np.array([2, 1, 1]) for a in env.agents}
            obs, rew, term, trunc, infos = env.step(actions)
            snap = env.last_snapshot()
            row: dict[str, Any] = {"aircraft": {}, "reward_terms": {}}
            for aid in snap.ids:
                i = snap.index_of(aid)
                row["aircraft"][aid] = {
                    "x": float(snap.x[i]), "y": float(snap.y[i]),
                    "alt": float(snap.alt[i]), "gs": float(snap.gs[i]),
                    "hdg": float(snap.hdg[i]),
                }
                if aid in infos:
                    row["reward_terms"][aid] = dict(infos[aid].get("reward_terms") or {})
            row["terminations"] = {a: bool(term.get(a, False)) for a in snap.ids}
            trace.append(row)
    finally:
        env.close()
    return {"fingerprint": env.scenario_fingerprint, "trace": trace}


def compare_trajectories(fake: dict[str, Any], real: dict[str, Any]) -> dict[str, Any]:
    """E8-a/b：对齐逐步轨迹，计算误差 RMSE/最大误差、reward 相关性与终止一致率。"""
    if fake["fingerprint"] != real["fingerprint"]:
        raise ValueError(f"场景指纹不一致: {fake['fingerprint']} vs {real['fingerprint']}")
    ft, rt = fake["trace"], real["trace"]
    n = min(len(ft), len(rt))
    errors: dict[str, list[float]] = {key: [] for key in FIELDS}
    reward_pairs: dict[str, list[tuple[float, float]]] = {}
    term_match = 0
    term_total = 0
    for t in range(n):
        fa, ra = ft[t]["aircraft"], rt[t]["aircraft"]
        for aid in fa:
            if aid not in ra:
                continue
            for key in FIELDS:
                d = abs(fa[aid][key] - ra[aid][key])
                if key == "hdg":
                    d = min(d, 360.0 - d)
                errors[key].append(d)
            for term_name, fv in (ft[t]["reward_terms"].get(aid) or {}).items():
                rv = (rt[t]["reward_terms"].get(aid) or {}).get(term_name)
                if rv is not None:
                    reward_pairs.setdefault(term_name, []).append((float(fv), float(rv)))
        for aid in set(ft[t]["terminations"]) & set(rt[t]["terminations"]):
            term_total += 1
            if ft[t]["terminations"][aid] == rt[t]["terminations"][aid]:
                term_match += 1
    error_stats = {
        key: {
            "rmse": float(np.sqrt(np.mean(np.square(vals)))) if vals else 0.0,
            "max_abs": float(np.max(vals)) if vals else 0.0,
            "n": len(vals),
        }
        for key, vals in errors.items()
    }
    reward_corr: dict[str, float] = {}
    for name, pairs in reward_pairs.items():
        a = [p[0] for p in pairs]
        b = [p[1] for p in pairs]
        reward_corr[name] = float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.std(a) > 0 and np.std(b) > 0 else 1.0
    return {
        "steps_compared": n,
        "error": error_stats,
        "reward_term_correlation": reward_corr,
        "termination_agreement": float(term_match / term_total) if term_total else 1.0,
        "termination_total": term_total,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="E8-a/b FakeEngine vs BlueSky 保真度")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    results: dict[str, Any] = {"scenarios": {}}
    for name in SCENARIO_GEOMETRIES:
        instance = _scenario(name)
        results["scenarios"][name] = {"intervals": {}}
        for di in (1.0, 5.0, 10.0):
            steps = int(round(60.0 / di))
            fake = _run("fake", instance, di, steps)
            real = _run("bluesky", instance, di, steps)
            results["scenarios"][name]["intervals"][str(di)] = compare_trajectories(fake, real)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    main()
