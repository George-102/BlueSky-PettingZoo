"""E2：保真度对照实验（平台 + 动作重放 vs 原生 BlueSky）。

运行：`uv run python experiments/e2_fidelity.py`
产出：results/e2_fidelity.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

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
OUT = ROOT / "results" / "e2_fidelity.json"

REF_LAT, REF_LON = 52.0, 4.0


class FixedProvider:
    def __init__(self, instance: ScenarioInstance) -> None:
        self.instance = instance

    def list_scenarios(self) -> list[str]:
        return [self.instance.spec.name]

    def build(self, name: str, seed: int, **overrides) -> ScenarioInstance:
        return self.instance

    def fingerprint(self, instance: ScenarioInstance) -> str:
        return instance.fingerprint


def _scenario() -> ScenarioInstance:
    bounds = AirspaceBounds()
    specs = [
        ("AC000", (-20000.0, 0.0), (20000.0, 0.0), 10000.0, 220.0),
        ("AC001", (0.0, -20000.0), (0.0, 20000.0), 10000.0, 220.0),
    ]
    flights = []
    for fid, start, end, alt, spd in specs:
        wps = []
        for x, y in (start, end):
            lat, lon = local_to_latlon(x, y, REF_LAT, REF_LON)
            wps.append(Waypoint(lat=lat, lon=lon, alt=alt, speed=spd))
        flights.append(FlightPlanSpec(fid, 0.0, spd, alt, wps))
    spec = ScenarioSpec("e2_fidelity", 0, len(flights), "medium", "easy", bounds, flights, False)
    return ScenarioInstance(spec=spec, flights=flights, fingerprint="e2-fidelity")


def _run_platform(decision_interval: float, steps: int) -> list[dict]:
    instance = _scenario()
    cfg = {
        "simulation": {"dt_sim": 0.1, "decision_interval": decision_interval},
        "termination": {"los_tolerance": 1e6, "task_timeout": 1e6, "max_episode_time": 1e6},
    }
    env = BlueSkyParallelEnv(
        engine="bluesky", config=cfg, scenario="e2_fidelity", scenario_provider=FixedProvider(instance)
    )
    samples = []
    try:
        obs, infos = env.reset(seed=0)
        for _ in range(steps):
            if not env.agents:
                break
            actions = {a: np.array([2, 1, 1]) for a in env.agents}
            env.step(actions)
            snap = env.last_snapshot()
            row = []
            for aid in ("AC000", "AC001"):
                if aid not in snap.ids:
                    continue
                i = snap.index_of(aid)
                row.append(
                    {
                        "id": aid,
                        "x": float(snap.x[i]),
                        "y": float(snap.y[i]),
                        "alt": float(snap.alt[i]),
                        "gs": float(snap.gs[i]),
                        "hdg": float(snap.hdg[i]),
                    }
                )
            samples.append({"sim_time": float(snap.sim_time), "aircraft": row})
    finally:
        env.close()
    return samples


def _run_reference(decision_interval: float, steps: int) -> list[dict]:
    out = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts" / "vanilla_bluesky_reference.py"), str(decision_interval), str(steps)],
        text=True,
        cwd=str(ROOT),
    )
    return json.loads(out.strip().splitlines()[-1])["samples"]


def main() -> dict:
    results: dict = {"intervals": {}}
    for di in (1.0, 5.0, 10.0):
        steps = int(round(60.0 / di))
        plat = _run_platform(di, steps)
        ref = _run_reference(di, steps)
        n = min(len(plat), len(ref))
        diffs = {"x": [], "y": [], "alt": [], "gs": [], "hdg": []}
        for t in range(n):
            pa = {a["id"]: a for a in plat[t]["aircraft"]}
            ra = {a["id"]: a for a in ref[t]["aircraft"]}
            for aid in pa:
                if aid not in ra:
                    continue
                for key in diffs:
                    d = abs(pa[aid][key] - ra[aid][key])
                    if key == "hdg":
                        d = min(d, 360.0 - d)
                    diffs[key].append(d)
        stats = {
            key: {
                "max_abs": float(np.max(vals)) if vals else 0.0,
                "mean_abs": float(np.mean(vals)) if vals else 0.0,
            }
            for key, vals in diffs.items()
        }
        results["intervals"][str(di)] = {"steps": n, "error": stats}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    main()
