"""E4：MARL 基准实验（Random / Rule-based / IPPO / MAPPO）。

快速模式：`uv run python experiments/e4_marl.py`
完整模式：`uv run python experiments/e4_marl.py --full`
产出：results/e4_marl.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bluesky_pettingzoo.baselines.random_policy import RandomPolicy
from bluesky_pettingzoo.baselines.rule_based import RuleBasedPolicy
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.evaluation.evaluator import Evaluator
from bluesky_pettingzoo.evaluation.run_meta import collect_run_meta, write_run_meta
from bluesky_pettingzoo.marl.ippo import IPPOTrainer
from bluesky_pettingzoo.marl.mappo import MAPPOTrainer
from bluesky_pettingzoo.marl.ppo import run_training

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e4_marl.json"


def _metrics_summary(agg: dict) -> dict:
    out = {}
    for key in (
        "collision_count", "los_count", "conflict_rate", "task_completion_rate",
        "avg_flight_time", "episode_return", "env_steps_per_sec",
    ):
        if key in agg:
            out[key] = {"mean": agg[key]["mean"], "std": agg[key]["std"]}
    return out


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    scenarios = ["crossing", "merging", "dense"] if args.full else ["crossing"]
    train_seeds = [0, 1, 2, 3, 4] if args.full else [0]
    eval_seeds = list(range(20)) if args.full else [0, 1, 2]
    train_steps = 4096 if args.full else 512
    methods = ["random", "rule", "ippo", "mappo"]

    results: dict = {"config": {"full": args.full, "scenarios": scenarios, "train_seeds": train_seeds,
                                "eval_seeds": eval_seeds, "train_steps": train_steps}, "runs": []}
    for scenario in scenarios:
        n_aircraft = 4 if scenario != "dense" else 10
        for method in methods:
            for seed in train_seeds:
                cfg = {
                    "scenario": {"name": scenario, "n_aircraft": n_aircraft, "seed": seed},
                    "termination": {"los_tolerance": 100.0},
                }
                env = BlueSkyParallelEnv(engine="fake", config=cfg)
                try:
                    if method == "random":
                        policy = RandomPolicy(seed)
                        ev = Evaluator(config=cfg, engine="fake", seeds=eval_seeds)
                        records = ev.run(env=env, policy=policy)
                        agg = ev.aggregate(records)
                        train_hist: list[dict] = []
                    elif method == "rule":
                        policy = RuleBasedPolicy()
                        ev = Evaluator(config=cfg, engine="fake", seeds=eval_seeds)
                        records = ev.run(env=env, policy=policy)
                        agg = ev.aggregate(records)
                        train_hist = []
                    else:
                        cls = IPPOTrainer if method == "ippo" else MAPPOTrainer
                        trainer = cls(env=env, hidden=[64, 64], epochs=4, minibatch_size=128, seed=seed)
                        hist = run_training(trainer, total_steps=train_steps, rollout_steps=256, seed=seed)
                        train_hist = hist["history"]
                        res = trainer.evaluate(env=env, seeds=eval_seeds)
                        agg = res["aggregate"]
                    summary = _metrics_summary(agg)
                    run = {
                        "scenario": scenario,
                        "method": method,
                        "seed": seed,
                        "metrics": summary,
                        "training_history": [
                            {k: float(v) for k, v in h.items()} for h in train_hist
                        ],
                    }
                    results["runs"].append(run)
                    print(
                        f"{scenario:8s} {method:6s} seed={seed} "
                        f"ret={summary.get('episode_return', {}).get('mean', 0.0):.2f} "
                        f"coll={summary.get('collision_count', {}).get('mean', 0.0):.2f} "
                        f"comp={summary.get('task_completion_rate', {}).get('mean', 0.0):.2f}"
                    )
                finally:
                    env.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_run_meta(collect_run_meta(), ROOT / "results" / "e4_run_meta.json")
    return results


if __name__ == "__main__":
    main()
