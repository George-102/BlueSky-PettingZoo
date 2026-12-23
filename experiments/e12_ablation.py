"""真实引擎消融复现（exp-012）：奖励共享 λ 与决策间隔两个独立维度（非全交叉）。

设计口径
--------
- 两个维度独立扫描：
  * ``reward_lambda``：``λ ∈ {0, 0.5, 1}``（基线 ``λ=0`` 直接复用 Tier B 与 E8-c fake 已完成的 run）；
  * ``decision_interval``：``dt ∈ {1, 5, 10} s``（基线 ``dt=5 s`` 同上复用）；
- 方法与超参：IPPO 与 MAPPO，3 训练种子（0,1,2）× 10 评估种子（0..9），训练预算、rollout、PPO 超参
  与 Tier B ``e4_real.yaml`` 完全一致；
- 同时在 FakeEngine 上用**完全相同**的预算、种子与超参跑对照组（fake 协议），使“与 FakeEngine
  口径的差异”来自同设计配对对比，而不是跨预算硬比旧 E5 小规模结果；
- 统计口径：两级聚合（先在训练种子内对评估种子取均值，再跨训练种子聚合）；配对差值按训练种子配对，
  95% CI 用固定重采样种子的 bootstrap；n_train_seeds=3 的统计功效限制显式写入报告；
- 完整性：任何点的 run 集合、done 状态、训练步数、协议哈希或逐评估种子指标不满足要求时，
  校验报错、非零退出且不生成报告与图表。

用法
----
    uv run python experiments/e12_ablation.py --train-real --train-fake --workers 10
    uv run python experiments/e12_ablation.py --report
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from bluesky_pettingzoo.config.protocol import ExperimentProtocol, load_protocol
from bluesky_pettingzoo.experiment.run_store import ProgressRecord, atomic_write_json
from bluesky_pettingzoo.experiment.runner import TRAINED_METHODS, run_protocol

ROOT = Path(__file__).resolve().parents[1]

ABLATION_METRICS: tuple[str, ...] = (
    "task_completion_rate",
    "episode_return",
    "collision_count",
    "los_count",
    "conflict_rate",
)

NONPARAMETRIC_POWER_NOTE = (
    "每点仅 3 个独立训练种子：跨训练种子的置信区间与配对检验功效有限，"
    "差异以点估计、效应方向与逐种子配对差值如实呈现；不显著不等于无效应。"
)
INTERVAL_RETURN_NOTE = (
    "decision_interval 维度下不同间隔的 episode_return 绝对值不可直接比较（奖励累计步数不同）；"
    "跨间隔比较以完成率、碰撞数、LoS、冲突率为准。另注意 Dense 场景进入间隔 spacing=2*decision_interval "
    "随 dt 同步缩放，属于该维度的场景内耦合效应。"
)
REWARD_LAMBDA_NOTE = (
    "reward.lambda 为 shared 奖励混合系数 λ：r=(1-λ)*r_individual + λ*mean(r_individual)，λ∈[0,1]。"
)


def _point_entry(dimension: str, value: float, is_ref: bool, stem: str | None) -> dict[str, Any]:
    if is_ref:
        real = {
            "protocol": "experiments/protocols/e4_real.yaml",
            "summary": "results/e4_real.json",
            "run_root": "results",
        }
        fake = {
            "protocol": "experiments/protocols/e8c_fake.yaml",
            "summary": "results/e8c_fake.json",
            "run_root": "results",
        }
    else:
        assert stem is not None
        real = {
            "protocol": f"experiments/protocols/{stem}.yaml",
            "summary": f"results/exp012_real/{stem}.json",
            "run_root": "results/exp012_real",
        }
        fake_stem = f"{stem}_fake"
        fake = {
            "protocol": f"experiments/protocols/{fake_stem}.yaml",
            "summary": f"results/exp012_fake/{fake_stem}.json",
            "run_root": "results/exp012_fake",
        }
    return {
        "dimension": dimension,
        "value": float(value),
        "is_reference": bool(is_ref),
        "real": real,
        "fake": fake,
    }


POINT_SPECS: tuple[dict[str, Any], ...] = (
    _point_entry("reward_lambda", 0.0, True, None),
    _point_entry("reward_lambda", 0.5, False, "exp012_lambda_0p5"),
    _point_entry("reward_lambda", 1.0, False, "exp012_lambda_1p0"),
    _point_entry("decision_interval", 1.0, False, "exp012_interval_1"),
    _point_entry("decision_interval", 5.0, True, None),
    _point_entry("decision_interval", 10.0, False, "exp012_interval_10"),
)


def two_level_stats(runs: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    """两级聚合：run 内对评估种子均值 → 跨训练种子聚合（以 train_seed 升序对齐）。"""
    ordered = sorted(runs, key=lambda r: int(r["seed"]))
    run_means: list[float] = []
    seeds: list[int] = []
    for r in ordered:
        vals = (r.get("per_seed") or {}).get(metric)
        if not vals:
            m = r.get("metrics", {}).get(metric)
            if not m:
                raise ValueError(f"run {r.get('seed')} 缺少指标 {metric} 的 per_seed/metrics")
            run_means.append(float(m["mean"]))
        else:
            run_means.append(float(np.mean(vals)))
        seeds.append(int(r["seed"]))
    arr = np.asarray(run_means, dtype=float)
    return {
        "metric": metric,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "n_train_seeds": int(arr.size),
        "seeds": seeds,
        "run_means": run_means,
    }


def paired_delta(
    test_means: list[float], ref_means: list[float], *, seed: int = 0, n_boot: int = 10000
) -> dict[str, Any]:
    """按训练种子配对的均值差与 bootstrap 95% CI（固定重采样种子，可复现）。"""
    if len(test_means) != len(ref_means):
        raise ValueError(f"配对样本长度不一致: {len(test_means)} vs {len(ref_means)}")
    t = np.asarray(test_means, dtype=float)
    r = np.asarray(ref_means, dtype=float)
    diffs = t - r
    ref_mean = float(np.mean(r))
    rel_delta = (float(np.mean(diffs)) / abs(ref_mean)) if abs(ref_mean) > 1e-12 else None
    rng = np.random.default_rng(seed)
    n = int(diffs.size)
    boot = np.empty(int(n_boot), dtype=float)
    for i in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        boot[i] = float(np.mean(diffs[idx]))
    return {
        "mean_delta": float(np.mean(diffs)),
        "rel_delta": rel_delta,
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "seed_deltas": [float(x) for x in diffs],
        "n_boot": int(n_boot),
        "seed": int(seed),
        "pairing_unit": "train_seed",
    }


def _spec_map(protocol: ExperimentProtocol) -> dict[str, Any]:
    return {spec.key(): spec for spec in protocol.expand_runs()}


def validate_point_runs(
    protocol: ExperimentProtocol,
    payload: dict[str, Any],
    run_root: str | Path,
    *,
    require_progress_files: bool = True,
) -> list[str]:
    """核对 run 集合不重不漏、状态 done、预算、协议哈希与逐评估种子指标完整一致。"""
    problems: list[str] = []
    expected = _spec_map(protocol)
    runs = payload.get("runs") or []
    seen: dict[str, int] = {}
    for r in runs:
        key = f"{protocol.name}/{r.get('scenario')}/{r.get('method')}/seed{r.get('seed')}"
        seen[key] = seen.get(key, 0) + 1
    for key in sorted(expected):
        if seen.get(key, 0) == 0:
            problems.append(f"缺少 run: {key}")
        elif seen.get(key, 0) > 1:
            problems.append(f"重复 run: {key} x{seen[key]}")
    extra = sorted(set(seen) - set(expected))
    for key in extra:
        problems.append(f"协议外多余 run: {key}")

    sha = protocol.sha256()
    root = Path(run_root)
    for r in runs:
        if r.get("scenario") not in {s.name for s in protocol.scenarios}:
            continue
        key = f"{protocol.name}/{r.get('scenario')}/{r.get('method')}/seed{r.get('seed')}"
        spec = next(
            (s for s in protocol.expand_runs() if s.scenario == r.get("scenario") and s.method == r.get("method") and s.seed == r.get("seed")),
            None,
        )
        if spec is None:
            continue
        metrics = r.get("metrics") or {}
        per_seed = r.get("per_seed") or {}
        for m in ABLATION_METRICS:
            if m not in metrics:
                problems.append(f"{key} 缺指标 {m}")
            vals = per_seed.get(m)
            if not isinstance(vals, list) or len(vals) != len(protocol.eval_seeds):
                problems.append(f"{key} 的 per_seed[{m}] 长度不等于 {len(protocol.eval_seeds)}")
            elif m in metrics and abs(float(np.mean(vals)) - float(metrics[m]["mean"])) > 1e-4:
                problems.append(f"{key} 的 per_seed[{m}] 均值与 metrics 不一致")
        if require_progress_files:
            rd = spec.run_dir(root)
            prog = ProgressRecord.load(rd / "progress.json")
            if prog is None:
                problems.append(f"{key} 缺 progress.json ({rd})")
            else:
                if prog.status != "done":
                    problems.append(f"{key} 状态为 {prog.status}，非 done")
                # runner 仅对训练方法累计训练步数；random/rule 基线不训练，done_steps 恒为 0
                expected_steps = int(spec.train_steps) if spec.method in TRAINED_METHODS else 0
                if int(prog.done_steps) != expected_steps:
                    problems.append(f"{key} done_steps={prog.done_steps} 与预期 {expected_steps} 不符")
                if prog.protocol_sha256 and prog.protocol_sha256 != sha:
                    problems.append(f"{key} progress 协议哈希与协议文件不一致")
    return problems


def _load_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"缺少结果文件: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _rel_path(p: str) -> str:
    return p


def train_points(
    side: str, *, workers: int, max_retries: int = 2, log=print
) -> None:
    """对非参考点按协议串行调度（协议内部多 run 并发），全部支持 --resume 续训。"""
    if side not in ("real", "fake"):
        raise ValueError(side)
    for entry in POINT_SPECS:
        if entry["is_reference"]:
            continue
        spec_cfg = entry[side]
        proto_path = ROOT / spec_cfg["protocol"]
        out_path = ROOT / spec_cfg["summary"]
        run_root = ROOT / spec_cfg["run_root"]
        protocol = load_protocol(proto_path)
        log(f"[exp-012] 开始训练 {protocol.name} ({len(protocol.expand_runs())} runs, workers={workers})")
        run_protocol(
            protocol,
            device="cpu",
            out_path=out_path,
            meta_path=out_path.with_name(f"{protocol.name}_run_meta.json"),
            run_root=run_root,
            resume=True,
            isolated=True,
            max_retries=max_retries,
            max_workers=workers,
            log=log,
        )


def common_scenarios_methods(
    data: dict[tuple[str, float, str], list[dict[str, Any]]],
) -> list[tuple[str, str]]:
    """返回所有点/引擎侧共同存在的 (scenario, method) 组合（参考点独有的 random/rule 基线不参与配对）。"""
    keys = [{(r["scenario"], r["method"]) for r in runs} for runs in data.values()]
    if not keys:
        raise RuntimeError("exp-012 无可用数据点")
    common = sorted(set.intersection(*keys))
    if not common:
        raise RuntimeError("exp-012 各点/引擎侧间无共同的 (scenario, method) 组合")
    return common


def build_report(*, seed_base: int = 20261223) -> dict[str, Any]:
    """从已完成结果 JSON 构建 exp-012 报告；任何不完整即抛 RuntimeError。"""
    all_problems: list[str] = []
    proto_cache: dict[str, ExperimentProtocol] = {}
    payload_cache: dict[str, dict[str, Any]] = {}

    def _get(proto_rel: str, summary_rel: str) -> tuple[ExperimentProtocol, dict[str, Any]]:
        if proto_rel not in proto_cache:
            proto_cache[proto_rel] = load_protocol(ROOT / proto_rel)
        if summary_rel not in payload_cache:
            payload_cache[summary_rel] = _load_summary(ROOT / summary_rel)
        return proto_cache[proto_rel], payload_cache[summary_rel]

    # 每个点/侧的数据
    data: dict[tuple[str, float, str], list[dict[str, Any]]] = {}
    point_protocols: dict[str, Any] = {}
    for entry in POINT_SPECS:
        for side in ("real", "fake"):
            cfg = entry[side]
            proto, payload = _get(cfg["protocol"], cfg["summary"])
            run_root = ROOT / cfg["run_root"]
            probs = validate_point_runs(proto, payload, run_root)
            for p in probs:
                all_problems.append(f"{entry['dimension']}={entry['value']}[{side}] {p}")
            # 按 (scenario, method) 组织，稍后用
            data[(entry["dimension"], float(entry["value"]), side)] = payload.get("runs", [])
            if not entry["is_reference"]:
                point_protocols[f"{entry['dimension']}={entry['value']}[{side}]"] = {
                    "protocol": cfg["protocol"],
                    "protocol_sha256": proto.sha256(),
                    "summary": cfg["summary"],
                    "engine": proto.engine,
                    "train_steps_by_scenario": dict(proto.train_steps_by_scenario),
                    "train_seeds": list(proto.train_seeds),
                    "eval_seeds": list(proto.eval_seeds),
                    "overrides": {s.name: dict(s.overrides) for s in proto.scenarios},
                }
    if all_problems:
        raise RuntimeError("exp-012 结果完整性校验失败:\n" + "\n".join(all_problems[:40]))

    report_dimensions: dict[str, Any] = {}
    scenarios_methods = common_scenarios_methods(data)

    for dim, values, ref_val in (
        ("reward_lambda", [0.0, 0.5, 1.0], 0.0),
        ("decision_interval", [1.0, 5.0, 10.0], 5.0),
    ):
        dim_out: dict[str, Any] = {"values": values, "reference_value": ref_val, "points": {}, "comparisons": {}}
        for side in ("real", "fake"):
            side_pts: dict[str, Any] = {}
            ref_runs = data[(dim, ref_val, side)]
            for val in values:
                runs = data[(dim, val, side)]
                by_sm: dict[str, Any] = {}
                for sc, m in scenarios_methods:
                    sub = [r for r in runs if r["scenario"] == sc and r["method"] == m]
                    ref_sub = [r for r in ref_runs if r["scenario"] == sc and r["method"] == m]
                    if not sub or not ref_sub:
                        raise RuntimeError(f"exp-012 缺失共同方法组合的 run: {sc}/{m}")
                    stats = {metric: two_level_stats(sub, metric) for metric in ABLATION_METRICS}
                    effects: dict[str, Any] = {}
                    if not (abs(val - ref_val) < 1e-9):
                        for idx, metric in enumerate(ABLATION_METRICS):
                            t_means = stats[metric]["run_means"]
                            r_means = two_level_stats(ref_sub, metric)["run_means"]
                            if stats[metric]["seeds"] != sorted(int(r["seed"]) for r in ref_sub):
                                raise RuntimeError(f"训练种子顺序不对齐: {sc}/{m} seed")
                            effects[metric] = paired_delta(
                                t_means, r_means, seed=seed_base + idx, n_boot=10000
                            )
                    by_sm[f"{sc}/{m}"] = {
                        "metrics": stats,
                        "delta_vs_reference": effects,
                    }
                side_pts[f"{val:g}"] = by_sm
            dim_out["points"][side] = side_pts

        # real vs fake 口径效应方向对照（仅非参考点）
        non_ref_vals = [v for v in values if abs(v - ref_val) > 1e-9]
        for sc, m in scenarios_methods:
            key = f"{sc}/{m}"
            for metric in ("task_completion_rate", "collision_count", "los_count"):
                pairs = []
                for val in non_ref_vals:
                    dr = dim_out["points"]["real"][f"{val:g}"][key]["delta_vs_reference"][metric]["mean_delta"]
                    df = dim_out["points"]["fake"][f"{val:g}"][key]["delta_vs_reference"][metric]["mean_delta"]
                    # 对完成率/比例类用 0.01 作为近似零阈值，对计数类用 0.05
                    eps = 0.01 if metric != "collision_count" and metric != "los_count" else 0.05
                    sr = 0 if abs(dr) < eps else (1 if dr > 0 else -1)
                    sf = 0 if abs(df) < eps else (1 if df > 0 else -1)
                    pairs.append(
                        {
                            "value": val,
                            "delta_real": dr,
                            "delta_fake": df,
                            "effect_gap_real_minus_fake": dr - df,
                            "same_direction": bool(sr == sf or sr == 0 or sf == 0),
                        }
                    )
                dim_out["comparisons"].setdefault(key, {})[metric] = pairs
        report_dimensions[dim] = dim_out

    protocols_meta = {
        "tier_b_real": {
            "protocol": "experiments/protocols/e4_real.yaml",
            "protocol_sha256": load_protocol(ROOT / "experiments/protocols/e4_real.yaml").sha256(),
            "summary": "results/e4_real.json",
        },
        "baseline_fake": {
            "protocol": "experiments/protocols/e8c_fake.yaml",
            "protocol_sha256": load_protocol(ROOT / "experiments/protocols/e8c_fake.yaml").sha256(),
            "summary": "results/e8c_fake.json",
        },
        **point_protocols,
    }
    return {
        "status": "ok",
        "design": {
            "cross_product": False,
            "methods": ["ippo", "mappo"],
            "train_seeds": [0, 1, 2],
            "eval_seeds": list(range(10)),
            "baseline_reuse": "λ=0 与 dt=5s 直接复用 Tier B（real）与 E8-c fake（fake）已完成 run，不重训",
        },
        "protocols": protocols_meta,
        "notes": {
            "power": NONPARAMETRIC_POWER_NOTE,
            "decision_interval": INTERVAL_RETURN_NOTE,
            "reward_lambda": REWARD_LAMBDA_NOTE,
            "aggregation": "两级聚合（训练种子内评估种子均值 → 跨训练种子均值±std）；配对差值按训练种子配对 bootstrap CI",
        },
        "dimensions": report_dimensions,
    }


def write_report_tables_and_figures(
    report: dict[str, Any], tables_dir: str | Path, figures_dir: str | Path, *, skip_figures: bool = False
) -> dict[str, Any]:
    tdir = Path(tables_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    rows: list[list[Any]] = []
    for dim, payload in report["dimensions"].items():
        for side in ("real", "fake"):
            for val_key, by_sm in payload["points"][side].items():
                for sm, sub in by_sm.items():
                    sc, method = sm.split("/")
                    for metric, st in sub["metrics"].items():
                        eff = sub["delta_vs_reference"].get(metric) or {}
                        rows.append(
                            [
                                dim,
                                side,
                                float(val_key),
                                sc,
                                method,
                                metric,
                                f"{st['mean']:.6f}",
                                f"{st['std']:.6f}",
                                st["n_train_seeds"],
                                "" if eff == {} else f"{eff['mean_delta']:.6f}",
                                "" if eff == {} else f"{eff['ci_low']:.6f}",
                                "" if eff == {} else f"{eff['ci_high']:.6f}",
                            ]
                        )
    csv_path = tdir / "e12_ablation.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "dimension", "engine_side", "value", "scenario", "method", "metric",
                "mean", "std", "n_train_seeds", "delta_mean", "delta_ci_low", "delta_ci_high",
            ]
        )
        w.writerows(rows)
    json_path = tdir / "e12_ablation_table.json"
    atomic_write_json(json_path, report["dimensions"])

    figs: list[str] = []
    if not skip_figures:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fdir = Path(figures_dir)
        fdir.mkdir(parents=True, exist_ok=True)
        for dim, fname, xlabel in (
            ("reward_lambda", "fig_exp012_reward_lambda.png", "reward sharing lambda"),
            ("decision_interval", "fig_exp012_decision_interval.png", "decision interval (s)"),
        ):
            values = report["dimensions"][dim]["values"]
            fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharex=True, constrained_layout=True)
            for j, sc in enumerate(("crossing", "merging", "dense")):
                for i, metric in enumerate(("task_completion_rate", "collision_count")):
                    ax = axes[i, j]
                    for method, marker in (("ippo", "o"), ("mappo", "s")):
                        for side, ls in (("real", "-"), ("fake", "--")):
                            ys = [
                                report["dimensions"][dim]["points"][side][f"{v:g}"][f"{sc}/{method}"]["metrics"][metric]["mean"]
                                for v in values
                            ]
                            es = [
                                report["dimensions"][dim]["points"][side][f"{v:g}"][f"{sc}/{method}"]["metrics"][metric]["std"]
                                for v in values
                            ]
                            ax.errorbar(
                                values, ys, yerr=es, marker=marker, linestyle=ls,
                                capsize=3, label=f"{method}/{side}", linewidth=1.4, markersize=4,
                            )
                    ax.set_title(f"{sc} · {metric}", fontsize=9)
                    ax.set_xlabel(xlabel, fontsize=8)
                    ax.grid(alpha=0.3, linestyle=":")
                    if i == 0 and j == 0:
                        ax.legend(fontsize=6, loc="best")
            path = fdir / fname
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            figs.append(str(path))
    return {"csv": str(csv_path), "json": str(json_path), "figures": figs}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="exp-012 真实引擎消融（奖励共享 λ 与决策间隔）")
    p.add_argument("--train-real", action="store_true", help="训练缺失/未完成的 real 非参考点 run")
    p.add_argument("--train-fake", action="store_true", help="训练缺失/未完成的 fake 非参考点 run")
    p.add_argument("--report", action="store_true", help="仅根据已有结果生成报告/表/图（不完整则非零退出）")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--out", default=str(ROOT / "results/e12_ablation.json"))
    p.add_argument("--tables-dir", default=str(ROOT / "results/tables"))
    p.add_argument("--figures-dir", default=str(ROOT / "figures"))
    p.add_argument("--skip-figures", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    do_train = args.train_real or args.train_fake
    if not args.report and not do_train:
        args.report = True
    t0 = time.perf_counter()
    if args.train_real:
        train_points("real", workers=args.workers, max_retries=args.max_retries)
    if args.train_fake:
        train_points("fake", workers=args.workers, max_retries=args.max_retries)
    if args.report:
        try:
            report = build_report()
        except (RuntimeError, FileNotFoundError) as exc:
            print(str(exc))
            return 1
        atomic_write_json(Path(args.out), report)
        written = write_report_tables_and_figures(
            report, args.tables_dir, args.figures_dir, skip_figures=args.skip_figures
        )
        print(json.dumps({"out": args.out, **written, "wall_s": round(time.perf_counter() - t0, 1)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
