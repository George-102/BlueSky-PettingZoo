"""轨迹级采样吞吐基准（train-004，fake 引擎）。"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.evaluation.run_meta import hardware_info
from bluesky_pettingzoo.marl.ippo import IPPOTrainer

ROOT = Path(__file__).resolve().parents[1]
CFG = {
    "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
    "termination": {"los_tolerance": 100.0},
}


def _run(n_workers: int, steps: int, engine: str = "fake") -> dict[str, Any]:
    env = BlueSkyParallelEnv(engine=engine, config=CFG)
    trainer = IPPOTrainer(
        env=env,
        hidden=[32, 32],
        epochs=1,
        minibatch_size=32,
        lr=0.001,
        seed=0,
        reward_scale=0.02,
        device="cpu",
    )
    try:
        t0 = time.perf_counter()
        buffer = trainer.collect_parallel(steps, seed=1000, n_workers=n_workers)
        wall = max(time.perf_counter() - t0, 1e-9)
        return {
            "n_workers": n_workers,
            "steps": int(buffer.ptr),
            "wall_time_s": round(wall, 4),
            "steps_per_sec": round(buffer.ptr / wall, 2),
            "sampler_stats": dict(trainer.last_sampler_stats),
        }
    finally:
        env.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="轨迹级多进程采样吞吐基准")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--workers", default="1,2,4,8")
    parser.add_argument(
        "--engine", default="fake", choices=("fake", "bluesky"),
        help="采样引擎（默认 fake；bluesky 用于真实引擎加速比复测）",
    )
    parser.add_argument("--out", default=str(ROOT / "results" / "rollout_sampler_bench.json"))
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    workers = [int(v) for v in args.workers.split(",") if v.strip()]

    rows = [_run(n, args.steps, engine=args.engine) for n in workers]
    baseline = next((r["steps_per_sec"] for r in rows if r["n_workers"] == 1), None)
    for row in rows:
        row["speedup_vs_1"] = (
            round(row["steps_per_sec"] / baseline, 3) if baseline else None
        )
    payload: dict[str, Any] = {
        "engine": args.engine,
        "scenario": "crossing",
        "n_aircraft": 2,
        "steps": args.steps,
        "platform": platform.platform(),
        "hardware": hardware_info("cpu"),
        "note": (
            "fake 引擎实现级基准"
            if args.engine == "fake"
            else "真实 BlueSky 引擎加速比复测（exp-010）"
        ),
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"written to {out}")
    return payload


if __name__ == "__main__":
    main()
