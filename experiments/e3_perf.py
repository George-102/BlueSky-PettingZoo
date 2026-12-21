"""E3：性能与可扩展性实验。

运行：`uv run python experiments/e3_perf.py [--engine bluesky|fake] [--steps 20]`
产出：results/e3_perf.json
"""
from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

from bluesky_pettingzoo.baselines.random_policy import RandomPolicy
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.evaluation.run_meta import collect_run_meta, write_run_meta

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e3_perf.json"


def run_case(n: int, engine: str, steps: int, seed: int = 0) -> dict:
    cfg = {
        "scenario": {"name": "dense", "n_aircraft": n, "seed": seed},
        "termination": {"los_tolerance": 1e6, "task_timeout": 1e6, "max_episode_time": 1e6},
    }
    env = BlueSkyParallelEnv(engine=engine, config=cfg)
    policy = RandomPolicy(seed)
    try:
        obs, infos = env.reset(seed=seed)
        latencies: list[float] = []
        tracemalloc.start()
        wall0 = time.perf_counter()
        done = 0
        while env.agents and done < steps:
            actions = {a: policy.act(obs[a], infos[a]["action_mask"]) for a in env.agents}
            t0 = time.perf_counter()
            obs, rew, term, trunc, infos = env.step(actions)
            latencies.append(time.perf_counter() - t0)
            done += 1
        wall = max(time.perf_counter() - wall0, 1e-9)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        n_sub = env._clock.n_substeps
        lat = np.asarray(latencies, dtype=float) * 1000.0
        return {
            "n_aircraft": n,
            "engine": engine,
            "steps": done,
            "wall_time": wall,
            "env_steps_per_sec": done / wall,
            "sim_steps_per_sec": done * n_sub / wall,
            "latency_ms_p50": float(np.percentile(lat, 50)) if len(lat) else 0.0,
            "latency_ms_p95": float(np.percentile(lat, 95)) if len(lat) else 0.0,
            "memory_peak_mb": peak / (1024 * 1024),
        }
    finally:
        env.close()


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="bluesky")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--n-list", default="1,5,10,20,50")
    parser.add_argument(
        "--out", default=str(OUT), help="结果 JSON 路径（默认 results/e3_perf.json）"
    )
    parser.add_argument(
        "--meta-out", default="", help="run_meta 路径（默认 <out 目录>/e3_run_meta.json）"
    )
    args = parser.parse_args()
    n_list = [int(x) for x in args.n_list.split(",")]
    rows = []
    for n in n_list:
        try:
            row = run_case(n, args.engine, args.steps)
            print(json.dumps(row, ensure_ascii=False))
            rows.append(row)
        except Exception as exc:  # noqa: BLE001
            print(f"n={n} failed: {exc}")
            rows.append({"n_aircraft": n, "engine": args.engine, "error": str(exc)})
    payload = {"engine": args.engine, "steps": args.steps, "cases": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    meta_out = Path(args.meta_out) if args.meta_out else out.parent / "e3_run_meta.json"
    write_run_meta(collect_run_meta(), meta_out)
    return payload


if __name__ == "__main__":
    main()
