"""E4：MARL 基准实验（Random / Rule-based / IPPO / MAPPO）。

快速模式：`uv run python experiments/e4_marl.py`
完整模式：`uv run python experiments/e4_marl.py --full`
可选：
  `--scenarios crossing,merging,dense`  只跑指定场景
  `--methods random,rule,ippo,mappo`    只跑指定方法
  `--merge-results`                     将本次结果合并进已有 results/e4_marl.json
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

# 完整模式训练预算：merging 为同高度汇入、持续 LoS，信用分配更难，需要更长预算
FULL_TRAIN_STEPS = {"crossing": 16384, "merging": 32768, "dense": 16384}


def _metrics_summary(agg: dict) -> dict:
    out = {}
    for key in (
        "collision_count", "los_count", "conflict_rate", "task_completion_rate",
        "avg_flight_time", "episode_return", "env_steps_per_sec",
    ):
        if key in agg:
            out[key] = {"mean": agg[key]["mean"], "std": agg[key]["std"]}
    return out


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--scenarios", default="")
    parser.add_argument("--methods", default="")
    parser.add_argument("--merge-results", action="store_true")
    parser.add_argument("--out", default="")
    parser.add_argument("--engine", default="fake", choices=("fake", "bluesky"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args(argv)
    out_path = Path(args.out) if args.out else OUT

    if args.scenarios:
        scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    else:
        scenarios = ["crossing", "merging", "dense"] if args.full else ["crossing"]
    methods = (
        [m.strip() for m in args.methods.split(",") if m.strip()]
        if args.methods
        else ["random", "rule", "ippo", "mappo"]
    )
    train_seeds = [0, 1, 2, 3, 4] if args.full else [0]
    eval_seeds = list(range(20)) if args.full else [0, 1, 2]
    train_steps_by_scenario = (
        {sc: FULL_TRAIN_STEPS[sc] for sc in scenarios} if args.full else {sc: 1024 for sc in scenarios}
    )
    rollout_steps = 1024
    train_seed_offset = 1000  # 训练场景种子与评估种子 0..19 不重叠

    config = {
        "full": args.full,
        "scenarios": ["crossing", "merging", "dense"] if args.full else scenarios,
        "train_seeds": train_seeds,
        "eval_seeds": eval_seeds,
        "train_steps_by_scenario": train_steps_by_scenario,
        "rollout_steps": rollout_steps,
        "train_seed_offset": train_seed_offset,
        "trainer": {
            "hidden": [64, 64], "epochs": 10, "minibatch_size": 64,
            "lr": 2e-3, "reward_scale": 0.02,
        },
    }
    runs: list[dict] = []
    if args.merge_results and out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        old_cfg = dict(old.get("config", {}))
        old_steps = dict(old_cfg.get("train_steps_by_scenario", {}))
        merged_cfg = dict(old_cfg)
        merged_cfg.update(config)
        merged_cfg["train_steps_by_scenario"] = {**old_steps, **train_steps_by_scenario}
        config = merged_cfg
        runs = [
            r for r in old.get("runs", [])
            if not (r["scenario"] in scenarios and r["method"] in methods)
        ]

    for scenario in scenarios:
        n_aircraft = 4 if scenario != "dense" else 10
        train_steps = train_steps_by_scenario[scenario]
        for method in methods:
            for seed in train_seeds:
                cfg = {
                    "scenario": {"name": scenario, "n_aircraft": n_aircraft, "seed": seed},
                    "termination": {"los_tolerance": 100.0},
                }
                env = BlueSkyParallelEnv(engine=args.engine, config=cfg)
                try:
                    if method == "random":
                        policy = RandomPolicy(seed)
                        ev = Evaluator(config=cfg, engine=args.engine, seeds=eval_seeds)
                        records = ev.run(env=env, policy=policy)
                        agg = ev.aggregate(records)
                        train_hist: list[dict] = []
                    elif method == "rule":
                        policy = RuleBasedPolicy()
                        ev = Evaluator(config=cfg, engine=args.engine, seeds=eval_seeds)
                        records = ev.run(env=env, policy=policy)
                        agg = ev.aggregate(records)
                        train_hist = []
                    else:
                        cls = IPPOTrainer if method == "ippo" else MAPPOTrainer
                        trainer = cls(
                            env=env, hidden=[64, 64], epochs=10, minibatch_size=64,
                            lr=2e-3, seed=seed, reward_scale=0.02, device=args.device,
                        )
                        hist = run_training(
                            trainer, total_steps=train_steps, rollout_steps=rollout_steps,
                            seed=train_seed_offset + seed,
                        )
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
                    runs.append(run)
                    print(
                        f"{scenario:8s} {method:6s} seed={seed} "
                        f"ret={summary.get('episode_return', {}).get('mean', 0.0):.2f} "
                        f"coll={summary.get('collision_count', {}).get('mean', 0.0):.2f} "
                        f"comp={summary.get('task_completion_rate', {}).get('mean', 0.0):.2f}",
                        flush=True,
                    )
                finally:
                    env.close()
    results: dict = {"config": config, "runs": runs}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_run_meta(collect_run_meta(), ROOT / "results" / "e4_run_meta.json")
    return results


if __name__ == "__main__":
    main()
