"""E5：消融与配置研究（K、决策间隔、奖励共享、交通密度）。

快速模式：`uv run python experiments/e5_ablation.py`
可选：`--engine {fake,bluesky}`、`--device {cpu,cuda}`
产出：results/e5_ablation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bluesky_pettingzoo.baselines.rule_based import RuleBasedPolicy
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.evaluation.evaluator import Evaluator
from bluesky_pettingzoo.evaluation.run_meta import collect_run_meta, write_run_meta
from bluesky_pettingzoo.marl.ippo import IPPOTrainer
from bluesky_pettingzoo.marl.ppo import run_training

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e5_ablation.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="E5 消融实验")
    parser.add_argument("--engine", default="fake", choices=("fake", "bluesky"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    return parser


def _eval_rule(overrides: dict, seeds: list[int], *, engine: str = "fake") -> dict:
    cfg = {
        "scenario": {"name": "crossing", "n_aircraft": 4, "seed": 0},
        "termination": {"los_tolerance": 100.0},
    }
    for section, values in overrides.items():
        cfg.setdefault(section, {}).update(values)
    ev = Evaluator(config=cfg, engine=engine, seeds=seeds)
    records = ev.run(policy=RuleBasedPolicy())
    agg = ev.aggregate(records)
    return {
        k: {"mean": agg[k]["mean"], "std": agg[k]["std"]}
        for k in ("collision_count", "los_count", "task_completion_rate", "episode_return")
        if k in agg
    }


def _eval_ippo(lambda_value: float, seed: int = 0, *, engine: str = "fake", device: str = "cpu") -> dict:
    cfg = {
        "scenario": {"name": "crossing", "n_aircraft": 3, "seed": seed},
        "reward": {"lambda": lambda_value},
        "termination": {"los_tolerance": 100.0},
    }
    env = BlueSkyParallelEnv(engine=engine, config=cfg)
    try:
        trainer = IPPOTrainer(
            env=env, hidden=[64, 64], epochs=10, minibatch_size=64,
            lr=2e-3, seed=seed, reward_scale=0.02, device=device,
        )
        run_training(trainer, total_steps=2048, rollout_steps=1024, seed=1000 + seed)
        res = trainer.evaluate(env=env, seeds=[0, 1])
        agg = res["aggregate"]
        return {
            "episode_return": {"mean": agg["episode_return"]["mean"], "std": agg["episode_return"]["std"]},
            "task_completion_rate": {
                "mean": agg["task_completion_rate"]["mean"],
                "std": agg["task_completion_rate"]["std"],
            },
        }
    finally:
        env.close()


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    engine, device = args.engine, args.device
    seeds = [0, 1, 2]
    results: dict = {"dimensions": {}}
    # 1) 邻机数 K
    k_rows = []
    for k in (1, 3, 5, 10):
        m = _eval_rule({"observation": {"k": k}}, seeds, engine=engine)
        k_rows.append({"k": k, "metrics": m})
    results["dimensions"]["neighbor_k"] = k_rows
    # 2) 决策间隔
    di_rows = []
    for di in (1.0, 5.0, 10.0):
        m = _eval_rule({"simulation": {"decision_interval": di}}, seeds, engine=engine)
        di_rows.append({"decision_interval": di, "metrics": m})
    results["dimensions"]["decision_interval"] = di_rows
    # 3) 奖励共享（IPPO 小规模）
    lam_rows = []
    for lam in (0.0, 0.5, 1.0):
        m = _eval_ippo(lam, engine=engine, device=device)
        lam_rows.append({"lambda": lam, "metrics": m})
    results["dimensions"]["reward_lambda"] = lam_rows
    # 4) 交通密度（飞机数）
    dens_rows = []
    for n in (2, 4, 6):
        m = _eval_rule({"scenario": {"n_aircraft": n}}, seeds, engine=engine)
        dens_rows.append({"n_aircraft": n, "metrics": m})
    results["dimensions"]["traffic_density"] = dens_rows

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_run_meta(collect_run_meta(), ROOT / "results" / "e5_run_meta.json")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    main()
