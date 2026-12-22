"""回填 ``eval.json`` 的逐评估种子指标（stats-001 前置）。

背景
----
阶段二正式结果要求两级聚合：先在训练种子内对 10 个评估种子取均值（run 级标量），
再跨训练种子聚合；同时需要"按评估种子配对"的 bootstrap CI 与 Wilcoxon 检验。
v0.1.0 的 ``eval.json`` 只保存跨评估种子的 mean/std，无法支撑评估种子级配对。

本脚本不重新训练，只用已保存的 checkpoint 重新评估一遍已完成的 run，把
逐评估种子的原始指标写回 ``eval.json`` 的 ``per_seed`` 字段，并校验重算出的
均值与已存档均值一致（不一致则拒绝写入，保证回填不改变结论）。

用法
----
    uv run python experiments/backfill_eval_per_seed.py \
        --protocol experiments/protocols/e4_real.yaml \
        --run-root results \
        --out results/e4_real_eval_perseed.json
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from bluesky_pettingzoo.baselines.random_policy import RandomPolicy
from bluesky_pettingzoo.baselines.rule_based import RuleBasedPolicy
from bluesky_pettingzoo.config.protocol import ExperimentProtocol, RunSpec, load_protocol
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.core.types import EpisodeRecord
from bluesky_pettingzoo.evaluation.evaluator import Evaluator
from bluesky_pettingzoo.experiment.eval_perseed import (
    aggregate_metrics,
    compare_metrics,
    per_seed_metrics,
)
from bluesky_pettingzoo.experiment.run_store import atomic_write_json, load_checkpoint
from bluesky_pettingzoo.experiment.runner import (
    BASELINE_METHODS,
    SUMMARY_KEYS,
    build_trainer,
    run_config,
)

# 除 SUMMARY_KEYS 外，主表需要但 v0.1.0 汇总未保留的指标（安全类最小间隔等）。
EXTRA_KEYS: tuple[str, ...] = (
    "min_separation_h",
    "min_separation_v",
    "mean_agent_return",
    "maneuvers",
    "maneuvers_per_agent",
    "heading_deviation",
    "control_smoothness",
    "steps",
    "sim_time",
)

def evaluate_records(
    protocol: ExperimentProtocol,
    spec: RunSpec,
    checkpoint: Path,
    *,
    device: str = "cpu",
) -> list[EpisodeRecord]:
    """用已存档 checkpoint 重新评估，产出与评估种子一一对应的记录。"""
    cfg = run_config(protocol, spec)
    env = BlueSkyParallelEnv(engine=protocol.engine, config=cfg)
    try:
        if spec.method in BASELINE_METHODS:
            policy: Any = (
                RandomPolicy(spec.seed) if spec.method == "random" else RuleBasedPolicy()
            )
            ev = Evaluator(config=cfg, engine=protocol.engine, seeds=list(protocol.eval_seeds))
            return ev.run(env=env, policy=policy)
        trainer = build_trainer(spec.method, protocol, env, device, spec.seed)
        load_checkpoint(trainer, checkpoint)
        return trainer.evaluate(
            env=env, seeds=list(protocol.eval_seeds), engine=protocol.engine
        )["records"]
    finally:
        env.close()


def backfill_run(
    protocol: ExperimentProtocol,
    spec: RunSpec,
    run_dir: Path,
    *,
    device: str = "cpu",
    tolerance: float = 1e-6,
    write: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """回填单个 run 的逐评估种子指标。"""
    eval_path = run_dir / "eval.json"
    if not eval_path.exists():
        return {"run_key": spec.key(), "status": "missing_eval"}
    stored = json.loads(eval_path.read_text(encoding="utf-8"))
    already = stored.get("per_seed")
    if (
        not force
        and isinstance(already, dict)
        and already
        and list(stored.get("per_seed_eval_seeds", [])) == list(protocol.eval_seeds)
    ):
        return {"run_key": spec.key(), "status": "already_backfilled"}
    checkpoint = run_dir / "checkpoint.pt"
    if not checkpoint.exists():
        return {"run_key": spec.key(), "status": "missing_checkpoint"}
    started = time.perf_counter()
    records = evaluate_records(protocol, spec, checkpoint, device=device)
    per_seed = per_seed_metrics(records, list(protocol.eval_seeds))
    recomputed = aggregate_metrics(per_seed)
    cmp = compare_metrics(stored.get("metrics", {}), recomputed, tolerance)
    if cmp["mismatched"]:
        return {
            "run_key": spec.key(),
            "status": "inconsistent",
            "max_abs_diff": cmp["max_abs_diff"],
            "mismatched": cmp["mismatched"],
            "wall_time": time.perf_counter() - started,
        }
    payload = dict(stored)
    payload["metrics"] = {
        key: recomputed[key] for key in list(SUMMARY_KEYS) + list(EXTRA_KEYS) if key in recomputed
    }
    payload["per_seed"] = per_seed
    payload["per_seed_eval_seeds"] = list(protocol.eval_seeds)
    payload["per_seed_source"] = "backfill-eval"
    payload["per_seed_consistency"] = {
        "max_abs_diff": cmp["max_abs_diff"],
        "tolerance": tolerance,
        "ok": True,
    }
    if write:
        atomic_write_json(eval_path, payload)
    return {
        "run_key": spec.key(),
        "status": "backfilled",
        "metrics": len(per_seed),
        "max_abs_diff": cmp["max_abs_diff"],
        "wall_time": time.perf_counter() - started,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="回填 eval.json 的逐评估种子指标")
    parser.add_argument("--protocol", required=True, help="实验协议 YAML 路径")
    parser.add_argument("--run-root", default="results", help="运行根目录（含 runs/ 子目录）")
    parser.add_argument("--out", default="", help="回填摘要输出 JSON 路径")
    parser.add_argument("--device", default="cpu", help="评估前向设备")
    parser.add_argument("--workers", type=int, default=4, help="并发评估进程数（真实引擎需进程隔离）")
    parser.add_argument("--tolerance", type=float, default=1e-6, help="均值一致性容差")
    parser.add_argument("--scenarios", default="", help="逗号分隔的场景过滤")
    parser.add_argument("--methods", default="", help="逗号分隔的方法过滤")
    parser.add_argument("--limit", type=int, default=0, help="最多处理多少个 run（0=不限）")
    parser.add_argument("--dry-run", action="store_true", help="只校验不写回")
    parser.add_argument("--force", action="store_true", help="已有 per_seed 也重新回填")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="允许存在未完成/缺失的 run（分批回填时使用）",
    )
    return parser


def _find_spec(protocol: ExperimentProtocol, scenario: str, method: str, seed: int) -> RunSpec:
    for spec in protocol.expand_runs():
        if spec.scenario == scenario and spec.method == method and spec.seed == seed:
            return spec
    raise KeyError(f"协议 {protocol.name} 中没有 run: {scenario}/{method}/seed{seed}")


def _backfill_one(payload: dict[str, Any]) -> dict[str, Any]:
    """子进程入口：回填单个 run（真实引擎评估必须进程隔离）。"""
    protocol = load_protocol(payload["protocol"])
    spec = _find_spec(protocol, payload["scenario"], payload["method"], payload["seed"])
    return backfill_run(
        protocol,
        spec,
        spec.run_dir(Path(payload["run_root"])),
        device=payload.get("device", "cpu"),
        tolerance=payload.get("tolerance", 1e-6),
        write=not payload.get("dry_run", False),
        force=payload.get("force", False),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    protocol = load_protocol(args.protocol)
    root = Path(args.run_root)
    scenarios = {s for s in args.scenarios.split(",") if s}
    methods = {m for m in args.methods.split(",") if m}
    tasks: list[dict[str, Any]] = []
    for spec in protocol.expand_runs():
        if scenarios and spec.scenario not in scenarios:
            continue
        if methods and spec.method not in methods:
            continue
        if args.limit and len(tasks) >= args.limit:
            break
        tasks.append(
            {
                "protocol": str(args.protocol),
                "run_root": str(root),
                "device": args.device,
                "tolerance": args.tolerance,
                "dry_run": args.dry_run,
                "force": args.force,
                "scenario": spec.scenario,
                "method": spec.method,
                "seed": spec.seed,
            }
        )

    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_backfill_one, tasks))
    else:
        results = [_backfill_one(task) for task in tasks]

    for item in results:
        print(json.dumps(item, ensure_ascii=False))
    inconsistent = [r for r in results if r["status"] == "inconsistent"]
    missing = [r for r in results if r["status"] in ("missing_eval", "missing_checkpoint")]
    summary = {
        "protocol": str(args.protocol),
        "protocol_sha256": protocol.sha256(),
        "run_root": str(root),
        "total": len(results),
        "backfilled": sum(1 for r in results if r["status"] == "backfilled"),
        "already_backfilled": sum(1 for r in results if r["status"] == "already_backfilled"),
        "inconsistent": len(inconsistent),
        "missing": len(missing),
        "results": results,
    }
    if args.out:
        atomic_write_json(Path(args.out), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False))
    if inconsistent:
        return 1
    if missing and not args.allow_missing:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
