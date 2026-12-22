"""E7 泛化实验（exp-007）：跨种子 / 密度 / 决策间隔 / 几何扰动的退化扫描。

口径
----
- 参考基线：**同一训练配置**（场景、训练密度、决策间隔 5 s、difficulty=easy），
  在**与变体相同的评估种子**上重新评估，保证退化幅度是配对比较；
- 变体维度：
  1. ``unseen_seeds``：评估种子 10..19（训练/调参从未使用）；
  2. ``density``：``n_aircraft ∈ {2,6,8,12}``（训练密度由协议决定，通常是 4 或 10）；
  3. ``decision_interval``：``{1,10} s``（训练值 5 s）；
  4. ``geometry``：``difficulty ∈ {medium,hard}``（训练值 easy；difficulty 控制
     几何抖动幅度：crossing 角度抖动 6/12/20 度，merging 进入间隔 10/8/6 s）。
- 产出：每个（场景，方法，维度，取值）的指标均值、逐种子值与相对参考基线的退化百分比。

已知口径限制（写入结果，供论文引用）
------------------------------------
- 泛化扫描是描述性退化分析，默认使用单个训练种子 + 少量评估种子，不做显著性推断；
- 跨决策间隔的回报绝对值不可直接比较（步数与奖励累计口径不同），结果中显式标注；
- MAPPO 在密度维度上训练时的集中式 Critic 输入维度为 ``1+13N_train``，
  与评估时的 ``1+13N_eval`` 不同；评估只用 Actor（argmax），因此不需 padding，
  但结果中标注 ``state_dim_mismatch`` 与两个维度值。
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from bluesky_pettingzoo.baselines.random_policy import RandomPolicy
from bluesky_pettingzoo.baselines.rule_based import RuleBasedPolicy
from bluesky_pettingzoo.config.protocol import ExperimentProtocol, RunSpec, load_protocol
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.evaluation.evaluator import Evaluator
from bluesky_pettingzoo.experiment.eval_perseed import per_seed_metrics
from bluesky_pettingzoo.experiment.run_store import atomic_write_json, load_checkpoint
from bluesky_pettingzoo.experiment.runner import BASELINE_METHODS, build_trainer, run_config

REPORT_METRICS: tuple[str, ...] = (
    "task_completion_rate",
    "episode_return",
    "collision_count",
    "los_count",
    "conflict_rate",
    "avg_flight_time",
    "min_separation_h",
)


def degradation_pct(value: float, reference: float) -> float | None:
    """相对退化百分比：负值表示优于参考基线。"""
    if abs(reference) < 1e-12:
        return None
    return (value - reference) / abs(reference) * 100.0


def variant_config(
    base_cfg: dict[str, Any],
    *,
    n_aircraft: int | None = None,
    decision_interval: float | None = None,
    difficulty: str | None = None,
) -> dict[str, Any]:
    """在训练配置上叠加一个泛化变体。"""
    cfg = json.loads(json.dumps(base_cfg))
    if n_aircraft is not None:
        cfg["scenario"]["n_aircraft"] = int(n_aircraft)
    if difficulty is not None:
        cfg["scenario"]["difficulty"] = str(difficulty)
    if decision_interval is not None:
        cfg.setdefault("simulation", {})["decision_interval"] = float(decision_interval)
    return cfg


def build_variants(
    base_cfg: dict[str, Any],
    train_n: int,
    densities: list[int],
    intervals: list[float],
    difficulties: list[str],
) -> list[dict[str, Any]]:
    """构造变体清单（reference 始终排第一）。"""
    variants: list[dict[str, Any]] = [
        {
            "dimension": "reference",
            "level": "train_config",
            "n_aircraft": train_n,
            "decision_interval": float(base_cfg.get("simulation", {}).get("decision_interval", 5.0)),
            "difficulty": str(base_cfg["scenario"].get("difficulty", "easy")),
        }
    ]
    for n in densities:
        if int(n) == int(train_n):
            continue
        variants.append(
            {
                "dimension": "density",
                "level": f"n={n}",
                "n_aircraft": int(n),
                "decision_interval": variants[0]["decision_interval"],
                "difficulty": variants[0]["difficulty"],
            }
        )
    for di in intervals:
        if abs(float(di) - variants[0]["decision_interval"]) < 1e-9:
            continue
        variants.append(
            {
                "dimension": "decision_interval",
                "level": f"dt={di}",
                "n_aircraft": train_n,
                "decision_interval": float(di),
                "difficulty": variants[0]["difficulty"],
            }
        )
    for diff in difficulties:
        if diff == variants[0]["difficulty"]:
            continue
        variants.append(
            {
                "dimension": "geometry",
                "level": f"difficulty={diff}",
                "n_aircraft": train_n,
                "decision_interval": variants[0]["decision_interval"],
                "difficulty": diff,
            }
        )
    return variants


def _find_spec(protocol: ExperimentProtocol, scenario: str, method: str, seed: int) -> RunSpec:
    for spec in protocol.expand_runs():
        if spec.scenario == scenario and spec.method == method and spec.seed == seed:
            return spec
    raise KeyError(f"协议 {protocol.name} 中没有 run: {scenario}/{method}/seed{seed}")


def _make_policy(spec: RunSpec) -> Any:
    if spec.method == "random":
        return RandomPolicy(spec.seed)
    if spec.method == "rule":
        return RuleBasedPolicy()
    return None


def evaluate_combo(payload: dict[str, Any]) -> dict[str, Any]:
    """评估一个（场景，方法，训练种子）组合的全部变体。"""
    protocol = load_protocol(payload["protocol"])
    scenario = payload["scenario"]
    method = payload["method"]
    seed = payload["seed"]
    root = Path(payload["run_root"])
    device = payload.get("device", "cpu")
    eval_seeds = list(payload["eval_seeds"])
    train_n = int(payload["train_n"])

    spec = _find_spec(protocol, scenario, method, seed)
    base_cfg = run_config(protocol, spec)
    run_dir = spec.run_dir(root)

    trainer: Any = None
    trainer_env: Any = None
    if method not in BASELINE_METHODS:
        checkpoint = run_dir / "checkpoint.pt"
        if not checkpoint.exists():
            return {
                "scenario": scenario,
                "method": method,
                "seed": seed,
                "status": "missing_checkpoint",
                "variants": [],
            }
        # 用训练配置构造 trainer（保证 Critic 输入维度与 checkpoint 一致），评估时换用变体环境
        trainer_env = BlueSkyParallelEnv(engine="fake", config=base_cfg)
        trainer = build_trainer(method, protocol, trainer_env, device, seed)
        load_checkpoint(trainer, checkpoint)

    variants = build_variants(
        base_cfg,
        train_n=train_n,
        densities=[int(x) for x in payload.get("densities", [])],
        intervals=[float(x) for x in payload.get("intervals", [])],
        difficulties=list(payload.get("difficulties", [])),
    )
    results: list[dict[str, Any]] = []
    try:
        for variant in variants:
            cfg = variant_config(
                base_cfg,
                n_aircraft=variant["n_aircraft"],
                decision_interval=variant["decision_interval"],
                difficulty=variant["difficulty"],
            )
            env = BlueSkyParallelEnv(engine=protocol.engine, config=cfg)
            try:
                ev = Evaluator(config=cfg, engine=protocol.engine, seeds=eval_seeds)
                # 基线策略每个变体重建一次，保证随机序列不跨变体漂移
                active_policy = trainer if trainer is not None else _make_policy(spec)
                records = ev.run(env=env, policy=active_policy)
            finally:
                env.close()
            per_seed = per_seed_metrics(records, eval_seeds)
            metrics: dict[str, Any] = {}
            for metric in REPORT_METRICS:
                values = per_seed.get(metric)
                if not values:
                    continue
                metrics[metric] = {
                    "mean": float(np.mean(values)),
                    "values": values,
                }
            results.append(
                {
                    **variant,
                    "eval_seeds": eval_seeds,
                    "state_dim_eval": 1 + 13 * int(variant["n_aircraft"]),
                    "state_dim_train": 1 + 13 * train_n,
                    "metrics": metrics,
                }
            )
    finally:
        if trainer_env is not None:
            trainer_env.close()

    reference = results[0] if results else {}
    ref_metrics = reference.get("metrics", {})
    for item in results:
        degradation: dict[str, Any] = {}
        for metric, payload_m in item["metrics"].items():
            ref = ref_metrics.get(metric)
            pct = degradation_pct(
                float(payload_m["mean"]), float(ref["mean"]) if ref else 0.0
            )
            degradation[metric] = pct
        item["degradation_pct"] = degradation
        if item["dimension"] == "density" and item["state_dim_eval"] != item["state_dim_train"]:
            item["state_dim_mismatch"] = True
            item["state_dim_note"] = (
                "MAPPO 训练时集中式 Critic 输入维度为 1+13N_train；"
                "评估只用 Actor（argmax），不需 padding/截断"
            )
        if item["dimension"] == "decision_interval":
            item["comparability_note"] = "跨决策间隔的回报绝对值不可直接比较"

    return {
        "scenario": scenario,
        "method": method,
        "seed": seed,
        "status": "ok",
        "train_n_aircraft": train_n,
        "train_decision_interval": float(
            base_cfg.get("simulation", {}).get("decision_interval", 5.0)
        ),
        "train_difficulty": str(base_cfg["scenario"].get("difficulty", "easy")),
        "variants": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="E7 泛化实验：跨种子/密度/决策间隔/几何扰动退化扫描")
    parser.add_argument("--protocol", required=True, help="训练协议 YAML（Tier B）")
    parser.add_argument("--run-root", default="results", help="运行根目录")
    parser.add_argument("--out", default="results/e7_generalization.json", help="结果 JSON 路径")
    parser.add_argument("--device", default="cpu", help="评估前向设备")
    parser.add_argument("--workers", type=int, default=4, help="并发评估进程数")
    parser.add_argument("--train-seeds", default="0", help="逗号分隔的训练种子（泛化扫描用）")
    parser.add_argument("--eval-seeds", default="0,1,2,3,4", help="变体评估种子")
    parser.add_argument("--unseen-seeds", default="10,11,12,13,14", help="未见评估种子")
    parser.add_argument("--densities", default="2,6,8,12", help="密度维度取值")
    parser.add_argument("--intervals", default="1,10", help="决策间隔维度取值（秒）")
    parser.add_argument("--difficulties", default="medium,hard", help="几何扰动难度取值")
    parser.add_argument("--scenarios", default="", help="逗号分隔的场景过滤")
    parser.add_argument("--methods", default="ippo,mappo,rule,random", help="逗号分隔的方法过滤")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    protocol = load_protocol(args.protocol)
    train_seeds = [int(s) for s in args.train_seeds.split(",") if s.strip()]
    eval_seeds = [int(s) for s in args.eval_seeds.split(",") if s.strip()]
    unseen_seeds = [int(s) for s in args.unseen_seeds.split(",") if s.strip()]
    scenarios = {s for s in args.scenarios.split(",") if s}
    methods = {m for m in args.methods.split(",") if m}

    tasks: list[dict[str, Any]] = []
    for spec in protocol.expand_runs():
        if spec.seed not in train_seeds:
            continue
        if scenarios and spec.scenario not in scenarios:
            continue
        if methods and spec.method not in methods:
            continue
        scenario_entry = next(s for s in protocol.scenarios if s.name == spec.scenario)
        tasks.append(
            {
                "protocol": args.protocol,
                "run_root": args.run_root,
                "device": args.device,
                "scenario": spec.scenario,
                "method": spec.method,
                "seed": spec.seed,
                "train_n": int(scenario_entry.n_aircraft),
                "eval_seeds": eval_seeds,
                "densities": [int(x) for x in args.densities.split(",") if x.strip()],
                "intervals": [float(x) for x in args.intervals.split(",") if x.strip()],
                "difficulties": [d for d in args.difficulties.split(",") if d.strip()],
            }
        )

    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            combos = list(pool.map(evaluate_combo, tasks))
    else:
        combos = [evaluate_combo(task) for task in tasks]

    # 未见评估种子单独跑一批（同一训练配置，不同种子集合）
    unseen_tasks = [dict(task, eval_seeds=unseen_seeds) for task in tasks]
    if args.workers > 1 and len(unseen_tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            unseen = list(pool.map(evaluate_combo, unseen_tasks))
    else:
        unseen = [evaluate_combo(task) for task in unseen_tasks]

    rows: list[dict[str, Any]] = []
    for combo in combos:
        for item in combo.get("variants", []):
            rows.append(
                {
                    "scenario": combo["scenario"],
                    "method": combo["method"],
                    "train_seed": combo["seed"],
                    "dimension": item["dimension"],
                    "level": item["level"],
                    "n_aircraft": item["n_aircraft"],
                    "decision_interval": item["decision_interval"],
                    "difficulty": item["difficulty"],
                    "eval_seeds": item["eval_seeds"],
                    "state_dim_train": item["state_dim_train"],
                    "state_dim_eval": item["state_dim_eval"],
                    "state_dim_mismatch": bool(item.get("state_dim_mismatch", False)),
                    "comparability_note": item.get("comparability_note", ""),
                    "metrics": item["metrics"],
                    "degradation_pct": item["degradation_pct"],
                }
            )
    for combo in unseen:
        for item in combo.get("variants", []):
            if item["dimension"] != "reference":
                continue
            rows.append(
                {
                    "scenario": combo["scenario"],
                    "method": combo["method"],
                    "train_seed": combo["seed"],
                    "dimension": "unseen_seeds",
                    "level": f"seeds={unseen_seeds}",
                    "n_aircraft": item["n_aircraft"],
                    "decision_interval": item["decision_interval"],
                    "difficulty": item["difficulty"],
                    "eval_seeds": item["eval_seeds"],
                    "state_dim_train": item["state_dim_train"],
                    "state_dim_eval": item["state_dim_eval"],
                    "state_dim_mismatch": False,
                    "comparability_note": "",
                    "metrics": item["metrics"],
                    "degradation_pct": item["degradation_pct"],
                }
            )

    summary = {
        "protocol": args.protocol,
        "protocol_sha256": protocol.sha256(),
        "eval_engine": protocol.engine,
        "train_seeds": train_seeds,
        "eval_seeds": eval_seeds,
        "unseen_eval_seeds": unseen_seeds,
        "densities": [int(x) for x in args.densities.split(",") if x.strip()],
        "intervals": [float(x) for x in args.intervals.split(",") if x.strip()],
        "difficulties": [d for d in args.difficulties.split(",") if d.strip()],
        "limits": {
            "descriptive_only": True,
            "note": (
                "泛化扫描为描述性退化分析，单训练种子 + 少量评估种子，"
                "不做显著性推断；跨决策间隔回报绝对值不可直接比较"
            ),
        },
        "rows": rows,
    }
    atomic_write_json(Path(args.out), summary)
    print(
        json.dumps(
            {
                "out": args.out,
                "combos": len(combos),
                "rows": len(rows),
                "unseen_rows": sum(1 for r in rows if r["dimension"] == "unseen_seeds"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
