"""E8-c sim-to-real 策略迁移（exp-011）。

对照口径
--------
- **A 组（sim 训练）**：在 FakeEngine 上按 Tier B 同预算、同超参训练的策略；
- **B 组（real 训练）**：在真实 BlueSky 引擎上训练的策略（Tier B，exp-006）；
- 两组都在**同一个真实引擎评估集**（相同评估种子集合）上评估，
  给出完成率 / LoS / 回报等指标的绝对落差与相对落差，并给出配对 bootstrap 95% CI。

用法
----
    uv run python experiments/e8c_sim2real.py \
        --real-protocol experiments/protocols/e4_real.yaml \
        --fake-protocol experiments/protocols/e8c_fake.yaml \
        --run-root results \
        --out results/e8c_sim2real.json
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from bluesky_pettingzoo.config.protocol import ExperimentProtocol, RunSpec, load_protocol
from bluesky_pettingzoo.experiment.eval_perseed import per_seed_metrics, relative_gap
from bluesky_pettingzoo.experiment.run_store import atomic_write_json
from bluesky_pettingzoo.experiment.runner import evaluate_checkpoint

REPORT_METRICS: tuple[str, ...] = (
    "episode_return",
    "task_completion_rate",
    "collision_count",
    "los_count",
    "conflict_rate",
    "avg_flight_time",
    "min_separation_h",
)


def paired_bootstrap_ci(
    a: list[float], b: list[float], *, seed: int = 0, n_boot: int = 10000
) -> dict[str, Any]:
    """配对 bootstrap 的均值差 95% CI（固定重采样种子，可复现）。"""
    if len(a) != len(b):
        raise ValueError(f"配对样本长度不一致: len(a)={len(a)} len(b)={len(b)}")
    if not a:
        raise ValueError("配对样本为空")
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    indices = rng.integers(0, n, size=(n_boot, n))
    means = diff[indices].mean(axis=1)
    return {
        "point": float(diff.mean()),
        "low": float(np.percentile(means, 2.5)),
        "high": float(np.percentile(means, 97.5)),
        "n": n,
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def _find_spec(protocol: ExperimentProtocol, scenario: str, method: str, seed: int) -> RunSpec:
    for spec in protocol.expand_runs():
        if spec.scenario == scenario and spec.method == method and spec.seed == seed:
            return spec
    raise KeyError(f"协议 {protocol.name} 中没有 run: {scenario}/{method}/seed{seed}")


def _load_stored_per_seed(run_dir: Path) -> dict[str, list[float]]:
    path = run_dir / "eval.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    per_seed = payload.get("per_seed")
    return per_seed if isinstance(per_seed, dict) else {}


def evaluate_pair(payload: dict[str, Any]) -> dict[str, Any]:
    """在真实引擎上评估 fake 训练策略，并与 real 训练策略逐评估种子配对比较。"""
    real_protocol = load_protocol(payload["real_protocol"])
    fake_protocol = load_protocol(payload["fake_protocol"])
    scenario = payload["scenario"]
    method = payload["method"]
    seed = payload["seed"]
    root = Path(payload["run_root"])
    device = payload.get("device", "cpu")
    eval_seeds = list(real_protocol.eval_seeds)

    real_spec = _find_spec(real_protocol, scenario, method, seed)
    fake_spec = _find_spec(fake_protocol, scenario, method, seed)
    fake_ckpt = fake_spec.run_dir(root) / "checkpoint.pt"
    real_dir = real_spec.run_dir(root)

    started = time.perf_counter()
    if not fake_ckpt.exists():
        return {
            "scenario": scenario,
            "method": method,
            "seed": seed,
            "status": "missing_fake_checkpoint",
        }
    fake_result = evaluate_checkpoint(
        real_protocol, real_spec, fake_ckpt, device=device, engine="bluesky"
    )
    fake_per_seed = per_seed_metrics(fake_result["records"], eval_seeds)

    real_per_seed = _load_stored_per_seed(real_dir)
    source = "stored_eval_json"
    if not real_per_seed:
        real_ckpt = real_dir / "checkpoint.pt"
        if not real_ckpt.exists():
            return {
                "scenario": scenario,
                "method": method,
                "seed": seed,
                "status": "missing_real_metrics",
            }
        real_result = evaluate_checkpoint(
            real_protocol, real_spec, real_ckpt, device=device, engine="bluesky"
        )
        real_per_seed = per_seed_metrics(real_result["records"], eval_seeds)
        source = "recomputed"

    metrics: dict[str, Any] = {}
    for metric in REPORT_METRICS:
        fake_vals = fake_per_seed.get(metric)
        real_vals = real_per_seed.get(metric)
        if not fake_vals or not real_vals or len(fake_vals) != len(real_vals):
            continue
        fake_mean = float(np.mean(fake_vals))
        real_mean = float(np.mean(real_vals))
        metrics[metric] = {
            "sim_trained_mean": fake_mean,
            "real_trained_mean": real_mean,
            "abs_gap": fake_mean - real_mean,
            "rel_gap": relative_gap(fake_vals, real_vals),
            "bootstrap_ci": paired_bootstrap_ci(fake_vals, real_vals),
            "sim_trained_values": fake_vals,
            "real_trained_values": real_vals,
        }
    return {
        "scenario": scenario,
        "method": method,
        "seed": seed,
        "status": "ok",
        "real_metrics_source": source,
        "eval_seeds": eval_seeds,
        "metrics": metrics,
        "wall_time": time.perf_counter() - started,
    }


def bootstrap_mean_ci(
    values: list[float], *, seed: int = 0, n_boot: int = 10000
) -> dict[str, Any]:
    """跨训练种子均值的 bootstrap 95% CI（固定重采样种子，可复现）。"""
    if not values:
        raise ValueError("聚合样本为空")
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    n = arr.size
    indices = rng.integers(0, n, size=(n_boot, n))
    means = arr[indices].mean(axis=1)
    return {
        "point": float(arr.mean()),
        "low": float(np.percentile(means, 2.5)),
        "high": float(np.percentile(means, 97.5)),
        "n": int(n),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "pairing_unit": "train_seed",
    }


def aggregate_by_group(
    runs: list[dict[str, Any]], metric: str
) -> dict[str, Any]:
    """两级聚合：run 内对评估种子取均值 → 跨训练种子聚合，附组级 bootstrap 95% CI。"""
    stage1: list[float] = []
    rel: list[float] = []
    sim_means: list[float] = []
    real_means: list[float] = []
    for run in runs:
        item = run.get("metrics", {}).get(metric)
        if not item:
            continue
        stage1.append(float(item["abs_gap"]))
        rel.append(float(item["rel_gap"]))
        sim_means.append(float(item["sim_trained_mean"]))
        real_means.append(float(item["real_trained_mean"]))
    if not stage1:
        return {}
    arr = np.asarray(stage1, dtype=float)
    abs_ci = bootstrap_mean_ci(stage1)
    rel_ci = bootstrap_mean_ci(rel)
    return {
        "metric": metric,
        "n_seeds": int(arr.size),
        "sim_trained_mean": float(np.mean(sim_means)),
        "real_trained_mean": float(np.mean(real_means)),
        "abs_gap_mean": float(np.mean(arr)),
        "abs_gap_std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "abs_gap_min": float(np.min(arr)),
        "abs_gap_max": float(np.max(arr)),
        "abs_gap_ci": abs_ci,
        "rel_gap_mean": float(np.mean(rel)),
        "rel_gap_ci": rel_ci,
        "seed_abs_gaps": stage1,
        "pairing_unit": "train_seed",
    }


def reaggregate_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """从已存储的 runs 重新计算 groups（幂等、不重跑仿真）。"""
    runs = summary.get("runs", [])
    groups: dict[str, Any] = {}
    for scenario, method in sorted({(r["scenario"], r["method"]) for r in runs}):
        subset = [r for r in runs if r["scenario"] == scenario and r["method"] == method]
        groups[f"{scenario}/{method}"] = {
            metric: aggregate_by_group(subset, metric) for metric in REPORT_METRICS
        }
    updated = dict(summary)
    updated["groups"] = groups
    updated["total"] = len(runs)
    updated["ok"] = sum(1 for r in runs if r.get("status") == "ok")
    return updated


def write_gap_csv(summary: dict[str, Any], csv_path: str | Path) -> None:
    """导出组级迁移落差表，单元格数值来自 summary['groups']（保留 6 位小数）。"""
    import csv

    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "group",
        "scenario",
        "method",
        "metric",
        "n_seeds",
        "sim_trained_mean",
        "real_trained_mean",
        "abs_gap_mean",
        "abs_gap_ci_low",
        "abs_gap_ci_high",
        "rel_gap_mean",
        "rel_gap_ci_low",
        "rel_gap_ci_high",
        "pairing_unit",
        "real_protocol_sha256",
        "fake_protocol_sha256",
    ]
    real_sha = str(summary.get("real_protocol_sha256", ""))
    fake_sha = str(summary.get("fake_protocol_sha256", ""))
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for group_key in sorted(summary.get("groups", {})):
            scenario, method = group_key.split("/", 1)
            for metric in REPORT_METRICS:
                entry = summary["groups"][group_key].get(metric) or {}
                if not entry:
                    continue
                writer.writerow(
                    {
                        "group": group_key,
                        "scenario": scenario,
                        "method": method,
                        "metric": metric,
                        "n_seeds": entry["n_seeds"],
                        "sim_trained_mean": f"{entry['sim_trained_mean']:.6f}",
                        "real_trained_mean": f"{entry['real_trained_mean']:.6f}",
                        "abs_gap_mean": f"{entry['abs_gap_mean']:.6f}",
                        "abs_gap_ci_low": f"{entry['abs_gap_ci']['low']:.6f}",
                        "abs_gap_ci_high": f"{entry['abs_gap_ci']['high']:.6f}",
                        "rel_gap_mean": f"{entry['rel_gap_mean']:.6f}",
                        "rel_gap_ci_low": f"{entry['rel_gap_ci']['low']:.6f}",
                        "rel_gap_ci_high": f"{entry['rel_gap_ci']['high']:.6f}",
                        "pairing_unit": entry["pairing_unit"],
                        "real_protocol_sha256": real_sha,
                        "fake_protocol_sha256": fake_sha,
                    }
                )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="E8-c sim-to-real 策略迁移对比")
    parser.add_argument("--real-protocol", default="experiments/protocols/e4_real.yaml", help="真实引擎训练协议 YAML")
    parser.add_argument("--fake-protocol", default="experiments/protocols/e8c_fake.yaml", help="FakeEngine 训练协议 YAML")
    parser.add_argument("--run-root", default="results", help="运行根目录（含 runs/ 子目录）")
    parser.add_argument("--out", default="results/e8c_sim2real.json", help="结果 JSON 路径")
    parser.add_argument("--csv", default="results/tables/e8c_sim2real.csv", help="组级落差 CSV 输出路径（空字符串则不写）")
    parser.add_argument("--reaggregate", action="store_true", help="仅从已有 --out JSON 重新聚合 groups 并导出 CSV，不重跑评估")
    parser.add_argument("--device", default="cpu", help="评估前向设备")
    parser.add_argument("--workers", type=int, default=2, help="并发评估进程数")
    parser.add_argument("--scenarios", default="", help="逗号分隔的场景过滤")
    parser.add_argument("--methods", default="", help="逗号分隔的方法过滤")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.reaggregate:
        existing = json.loads(Path(args.out).read_text(encoding="utf-8"))
        summary = reaggregate_summary(existing)
        atomic_write_json(Path(args.out), summary)
        if args.csv:
            write_gap_csv(summary, args.csv)
        print(json.dumps({"out": args.out, "csv": args.csv, "total": summary["total"], "ok": summary["ok"], "mode": "reaggregate"}, ensure_ascii=False))
        return 0 if summary["ok"] == summary["total"] else 1

    real_protocol = load_protocol(args.real_protocol)
    fake_protocol = load_protocol(args.fake_protocol)
    scenarios = {s for s in args.scenarios.split(",") if s}
    methods = {m for m in args.methods.split(",") if m}

    tasks: list[dict[str, Any]] = []
    for spec in fake_protocol.expand_runs():
        if scenarios and spec.scenario not in scenarios:
            continue
        if methods and spec.method not in methods:
            continue
        tasks.append(
            {
                "real_protocol": args.real_protocol,
                "fake_protocol": args.fake_protocol,
                "run_root": args.run_root,
                "device": args.device,
                "scenario": spec.scenario,
                "method": spec.method,
                "seed": spec.seed,
            }
        )

    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            runs = list(pool.map(evaluate_pair, tasks))
    else:
        runs = [evaluate_pair(task) for task in tasks]

    ok = [r for r in runs if r.get("status") == "ok"]
    summary = reaggregate_summary(
        {
            "real_protocol": args.real_protocol,
            "real_protocol_sha256": real_protocol.sha256(),
            "fake_protocol": args.fake_protocol,
            "fake_protocol_sha256": fake_protocol.sha256(),
            "eval_seeds": list(real_protocol.eval_seeds),
            "eval_engine": "bluesky",
            "total": len(runs),
            "ok": len(ok),
            "runs": runs,
        }
    )
    atomic_write_json(Path(args.out), summary)
    if args.csv:
        write_gap_csv(summary, args.csv)
    print(
        json.dumps(
            {
                "out": args.out,
                "total": len(runs),
                "ok": len(ok),
                "groups": sorted(summary["groups"]),
            },
            ensure_ascii=False,
        )
    )
    return 0 if len(ok) == len(runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
