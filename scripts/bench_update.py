"""PPO 更新耗时基准：对比 --device cpu 与 cuda（train-002 证据）。

用法：
  uv run python scripts/bench_update.py
  uv run python scripts/bench_update.py --devices cpu,cuda --steps 1024 --repeats 3 --out results/update_bench.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.marl.ippo import IPPOTrainer


def bench_device(device: str, steps: int, repeats: int) -> dict[str, Any]:
    cfg = {
        "scenario": {"name": "crossing", "n_aircraft": 4, "seed": 0},
        "termination": {"los_tolerance": 100.0},
    }
    env = BlueSkyParallelEnv(engine="fake", config=cfg)
    try:
        trainer = IPPOTrainer(
            env=env, hidden=[64, 64], epochs=10, minibatch_size=64, lr=2e-3,
            seed=0, reward_scale=0.02, device=device,
        )
        t0 = time.perf_counter()
        buf = trainer.collect(steps, seed=1000)
        collect_s = time.perf_counter() - t0
        if device == "cuda":
            torch.cuda.synchronize()
        update_times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            trainer.update(buf)
            if device == "cuda":
                torch.cuda.synchronize()
            update_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        trainer.evaluate(env=env, seeds=[0, 1, 2, 3, 4])
        eval_s = time.perf_counter() - t0
    finally:
        env.close()
    return {
        "collect_s": round(collect_s, 3),
        "update_s": [round(t, 3) for t in update_times],
        "update_min_s": round(min(update_times), 3),
        "eval_5seeds_s": round(eval_s, 3),
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="PPO 更新耗时基准（cpu vs cuda）")
    parser.add_argument("--devices", default="cpu")
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    payload: dict[str, Any] = {
        "env": {
            "cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "steps": args.steps,
        "repeats": args.repeats,
        "results": {},
    }
    for device in [d.strip() for d in args.devices.split(",") if d.strip()]:
        if device == "cuda" and not torch.cuda.is_available():
            payload["results"][device] = {"skipped": "CUDA 不可用"}
            print(f"[{device}] skipped: CUDA 不可用")
            continue
        payload["results"][device] = bench_device(device, args.steps, args.repeats)
        print(f"[{device}] {json.dumps(payload['results'][device], ensure_ascii=False)}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    main()
