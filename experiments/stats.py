"""统计检验与汇总报表（stats-001）。

口径（D16）：两级聚合——先在每个训练种子内对评估种子取均值，再跨训练种子聚合；
配对 bootstrap 95% CI（固定重采样种子）；配对 Wilcoxon 符号秩检验 + Holm 校正；
效应量（均值差 + Cliff's delta）。禁止把 episode 当独立样本：所有推断检验与配对 CI
一律在两阶段 stage1（每个训练种子内对评估种子取均值）之后、按训练种子配对执行。

结果 JSON 有两种配对单位：
- ``eval_seed``：run 含 ``per_seed[metric]`` 逐评估种子值（理想）；
- ``run``：仅含 run 级 ``metrics[metric].mean``（当前实验结果），按训练种子配对，
  报告中标注 ``pairing_unit=run``。

用法：
    uv run python experiments/stats.py results/e4_real.json --out results/tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_METRICS: list[str] = [
    "episode_return",
    "task_completion_rate",
    "collision_count",
    "los_count",
    "conflict_rate",
    "avg_flight_time",
]

METRIC_DIRECTIONS: dict[str, str] = {
    "task_completion_rate": "higher_better",
    "episode_return": "higher_better",
    "mean_agent_return": "higher_better",
    "min_separation_h": "higher_better",
    "min_separation_v": "higher_better",
    "collision_count": "lower_better",
    "los_count": "lower_better",
    "conflict_rate": "lower_better",
    "avg_flight_time": "lower_better",
    "maneuvers_per_agent": "lower_better",
}


def _metric_values(run: dict[str, Any], metric: str) -> tuple[list[float], str]:
    """返回一个 run 的配对值序列与其单位；优先 per_seed，降级到 run 级 mean。"""
    per_seed = run.get("per_seed") or {}
    values = per_seed.get(metric)
    if isinstance(values, list) and values:
        return [float(v) for v in values], "eval_seed"
    metrics = run.get("metrics") or {}
    entry = metrics.get(metric)
    if isinstance(entry, dict) and "mean" in entry:
        return [float(entry["mean"])], "run"
    raise ValueError(f"run 缺少指标 {metric!r}（既无 per_seed 也无 metrics.mean）")


def aggregate_runs(runs: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    """两级聚合：种子内对评估种子取均值 → 跨训练种子聚合 mean/std/min/max。"""
    stage1: list[float] = []
    units: set[str] = set()
    for run in runs:
        vals, unit = _metric_values(run, metric)
        stage1.append(float(np.mean(vals)))
        units.add(unit)
    arr = np.asarray(stage1, dtype=float)
    if arr.size == 0:
        raise ValueError(f"没有可聚合的 run（metric={metric!r}）")
    return {
        "metric": metric,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": int(arr.size),
        "pairing_unit": "eval_seed" if units == {"eval_seed"} else "run",
        "stage1": stage1,
    }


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


def wilcoxon_holm(
    pairs: dict[tuple[str, str], tuple[list[float], list[float]]],
) -> list[dict[str, Any]]:
    """配对 Wilcoxon 符号秩检验 + Holm 校正（多比较族系）。"""
    raw: list[dict[str, Any]] = []
    for (name_a, name_b), (a, b) in pairs.items():
        if len(a) != len(b) or not a:
            p_raw = 1.0
        else:
            diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
            if np.allclose(diff, 0.0):
                p_raw = 1.0
            else:
                try:
                    p_raw = float(wilcoxon(diff, zero_method="wilcox").pvalue)
                except ValueError:
                    p_raw = 1.0
        raw.append({"a": name_a, "b": name_b, "p_raw": p_raw})
    # Holm step-down
    order = sorted(range(len(raw)), key=lambda i: raw[i]["p_raw"])
    m = len(raw)
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        value = (m - rank) * raw[idx]["p_raw"]
        running = max(running, value)
        adjusted[idx] = min(1.0, running)
    out: list[dict[str, Any]] = []
    for row, p_holm in zip(raw, adjusted, strict=True):
        out.append({**row, "p_holm": float(p_holm), "significant": bool(p_holm < 0.05)})
    return out


def hierarchical_bootstrap_ci(
    runs: list[dict[str, Any]], metric: str, *, seed: int = 0, n_boot: int = 10000
) -> dict[str, Any]:
    """两级（层次）bootstrap 的 95% CI：先重采样训练种子，再在种子内重采样评估种子。

    这是 D16 两级聚合口径下的正确区间估计：评估种子只在训练种子内部重采样，
    不会把 3×10 个 episode 当作 30 个独立样本。固定随机种子，可复现。
    """
    per_seed: list[np.ndarray] = []
    for run in runs:
        values, _unit = _metric_values(run, metric)
        arr = np.asarray(values, dtype=float)
        if arr.size:
            per_seed.append(arr)
    if not per_seed:
        raise ValueError(f"没有可聚合的 run（metric={metric!r}）")
    rng = np.random.default_rng(seed)
    n_seeds = len(per_seed)
    boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        seed_idx = rng.integers(0, n_seeds, size=n_seeds)
        seed_means = []
        for i in seed_idx:
            arr = per_seed[int(i)]
            sub_idx = rng.integers(0, arr.size, size=arr.size)
            seed_means.append(float(arr[sub_idx].mean()))
        boot[b] = float(np.mean(seed_means))
    point = float(np.mean([arr.mean() for arr in per_seed]))
    return {
        "point": point,
        "low": float(np.percentile(boot, 2.5)),
        "high": float(np.percentile(boot, 97.5)),
        "n_seeds": n_seeds,
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def paired_stage1_pairs(
    runs: list[dict[str, Any]], scenario: str, metric: str, method_a: str, method_b: str
) -> tuple[list[float], list[float]]:
    """返回按训练种子对齐的 stage1（训练种子内评估种子均值）序列 (a_stage1, b_stage1)。

    这是 D16 两级聚合下唯一合法的显著性检验/配对 bootstrap 输入；绝不把 (seed, eval_seed)
    的多个 episode 值拼成独立样本。
    """
    stage_a: dict[int, float] = {}
    stage_b: dict[int, float] = {}
    for run in runs:
        if run.get("scenario") != scenario:
            continue
        method = str(run.get("method"))
        if method not in (method_a, method_b):
            continue
        vals, _unit = _metric_values(run, metric)
        seed = int(run.get("seed", -1))
        if method == method_a:
            stage_a[seed] = float(np.mean(vals))
        else:
            stage_b[seed] = float(np.mean(vals))
    common = sorted(set(stage_a) & set(stage_b))
    return [stage_a[s] for s in common], [stage_b[s] for s in common]


def paired_method_differences(
    runs: list[dict[str, Any]], scenario: str, metric: str, method_a: str, method_b: str
) -> list[float]:
    """按（训练种子，评估种子）逐 episode 差值（仅探索性诊断用；统计推断须用 paired_stage1_pairs）。"""
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for run in runs:
        if run.get("scenario") != scenario:
            continue
        key = (int(run.get("seed", -1)), str(run.get("method")))
        by_key[key] = run
    diffs: list[float] = []
    seeds = sorted({k[0] for k in by_key})
    for seed in seeds:
        run_a = by_key.get((seed, method_a))
        run_b = by_key.get((seed, method_b))
        if run_a is None or run_b is None:
            continue
        try:
            vals_a, unit_a = _metric_values(run_a, metric)
            vals_b, unit_b = _metric_values(run_b, metric)
        except ValueError:
            continue
        if unit_a != "eval_seed" or unit_b != "eval_seed":
            continue
        if len(vals_a) != len(vals_b):
            continue
        diffs.extend(float(a) - float(b) for a, b in zip(vals_a, vals_b, strict=True))
    return diffs


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down 多重比较校正（返回与输入同序的校正后 p 值）。"""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        value = (m - rank) * p_values[idx]
        running = max(running, value)
        adjusted[idx] = min(1.0, running)
    return adjusted


def _single_paired_wilcoxon(diffs: np.ndarray) -> float:
    if diffs.size < 2 or np.allclose(diffs, 0.0):
        return 1.0
    try:
        return float(wilcoxon(diffs, zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def build_significance_table(
    result: dict[str, Any],
    metrics: list[str],
    *,
    seed: int = 0,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """显著性表：同一场景内方法两两比较，按训练种子的 stage1 均值配对 + Holm 校正 + 效应量。

    每个方法对的样本数 n_pairs 等于共有训练种子数（Tier B 为 3），而非 3×10 个 episode。
    """
    runs = result.get("runs", [])
    scenarios = sorted({str(r.get("scenario")) for r in runs})
    rows: list[dict[str, Any]] = []
    max_n_seeds = 0
    for metric in metrics:
        direction = METRIC_DIRECTIONS.get(metric, "higher_better")
        family: list[dict[str, Any]] = []
        for scenario in scenarios:
            methods = sorted(
                {str(r.get("method")) for r in runs if r.get("scenario") == scenario}
            )
            for i, method_a in enumerate(methods):
                for method_b in methods[i + 1 :]:
                    a_vals, b_vals = paired_stage1_pairs(runs, scenario, metric, method_a, method_b)
                    if not a_vals:
                        continue
                    a_arr = np.asarray(a_vals, dtype=float)
                    b_arr = np.asarray(b_vals, dtype=float)
                    diff = a_arr - b_arr
                    n = int(diff.size)
                    max_n_seeds = max(max_n_seeds, n)
                    ci = paired_bootstrap_ci(a_vals, b_vals, seed=seed, n_boot=n_boot)
                    p_raw = _single_paired_wilcoxon(diff)
                    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
                    es = effect_size(a_vals, b_vals)
                    mean_diff = float(np.mean(diff))
                    # 方向调整差：正值恒表示 a 更优（安全指标方向按 METRIC_DIRECTIONS 换算）
                    dir_adj = mean_diff if direction == "higher_better" else -mean_diff
                    favors = "tie" if abs(dir_adj) < 1e-12 else ("a" if dir_adj > 0 else "b")
                    family.append(
                        {
                            "scenario": scenario,
                            "metric": metric,
                            "a": method_a,
                            "b": method_b,
                            "n_pairs": n,
                            "n_train_seeds": n,
                            "pairing_unit": "train_seed",
                            "mean_diff": mean_diff,
                            "direction_adjusted_mean_diff": float(dir_adj),
                            "metric_direction": direction,
                            "favors": favors,
                            "ci_low": float(ci["low"]),
                            "ci_high": float(ci["high"]),
                            "ci_seed": int(ci["seed"]),
                            "ci_n_boot": int(ci["n_boot"]),
                            "p_raw": p_raw,
                            "cliffs_delta": es["cliffs_delta"],
                            "cohens_dz": float(diff.mean() / sd) if sd > 0 else 0.0,
                        }
                    )
        for row, p_holm in zip(family, holm_adjust([r["p_raw"] for r in family]), strict=True):
            row["p_holm"] = float(p_holm)
            row["significant"] = bool(p_holm < 0.05)
        rows.extend(family)
    return {
        "source": "results JSON",
        "protocol_sha256": result.get("protocol_sha256", ""),
        "pairing_unit": "train_seed",
        "aggregation": "stage1（每训练种子内评估种子均值）后按训练种子配对",
        "family_definition": "同一指标下所有（场景 × 方法对）构成一个 Holm 多重比较族",
        "power_note": (
            "训练种子数很小（Tier B 为 3）时 Wilcoxon 可达最小双侧 p 值为 0.25，"
            "经 Holm 校正后几乎不会达到 0.05；不显著结果照报，显著性需结合效应量与 CI 解读"
        ),
        "n_train_seeds_max": max_n_seeds,
        "rows": rows,
    }


def effect_size(a: list[float], b: list[float]) -> dict[str, float]:
    """均值差 + Cliff's delta（非参数效应量，方向：a>b 为正）。"""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.size == 0 or arr_b.size == 0:
        return {"mean_diff": 0.0, "cliffs_delta": 0.0}
    gt = sum(int(x > y) for x in arr_a for y in arr_b)
    lt = sum(int(x < y) for x in arr_a for y in arr_b)
    delta = (gt - lt) / (arr_a.size * arr_b.size)
    if arr_a.size < 2 or arr_b.size < 2:
        return {"mean_diff": float(np.mean(arr_a) - np.mean(arr_b)), "cliffs_delta": float(delta), "cohens_d": 0.0}
    pooled = np.sqrt((np.var(arr_a, ddof=1) + np.var(arr_b, ddof=1)) / 2)
    d = float((np.mean(arr_a) - np.mean(arr_b)) / pooled) if pooled > 0 else 0.0
    return {
        "mean_diff": float(np.mean(arr_a) - np.mean(arr_b)),
        "cliffs_delta": float(delta),
        "cohens_d": d,
    }


def build_table(result: dict[str, Any], metrics: list[str]) -> dict[str, Any]:
    """从结果 JSON 生成主结果表（行=场景×方法，列=安全+效率指标）。"""
    runs = result.get("runs", [])
    keys = sorted({(r.get("scenario"), r.get("method")) for r in runs})
    rows: list[dict[str, Any]] = []
    for scenario, method in keys:
        subset = [r for r in runs if r.get("scenario") == scenario and r.get("method") == method]
        for metric in metrics:
            try:
                agg = aggregate_runs(subset, metric)
                ci = hierarchical_bootstrap_ci(subset, metric)
            except ValueError:
                continue  # 该指标在此方法下无数据（如基线无训练相关指标），跳过
            rows.append({
                "scenario": scenario,
                "method": method,
                "metric": metric,
                "mean": agg["mean"],
                "std": agg["std"],
                "n": agg["n"],
                "ci_low": ci["low"],
                "ci_high": ci["high"],
                "ci_n_seeds": ci["n_seeds"],
                "ci_n_boot": ci["n_boot"],
                "ci_seed": ci["seed"],
                "pairing_unit": agg["pairing_unit"],
            })
    return {
        "source": "results JSON",
        "protocol_sha256": result.get("protocol_sha256", ""),
        "rows": rows,
    }


def verify_consistency(
    result_path: str | Path, table_path: str | Path, *, strict: bool = False
) -> dict[str, Any]:
    """从结果 JSON 重算表内每个数字并逐格比对，不一致时抛 ValueError。"""
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    table = json.loads(Path(table_path).read_text(encoding="utf-8"))
    runs = result.get("runs", [])
    problems: list[str] = []
    trows = table.get("rows", [])
    keys_seen = [(r.get("scenario"), r.get("method"), r.get("metric")) for r in trows]
    if len(keys_seen) != len(set(keys_seen)):
        problems.append("表含重复 (scenario, method, metric) 行")
    if strict:
        mets = sorted({str(r.get("metric")) for r in trows}) if trows else list(DEFAULT_METRICS)
        expected = build_table(result, mets)
        exp_keys = {(r["scenario"], r["method"], r["metric"]) for r in expected["rows"]}
        got_keys = set(keys_seen)
        if exp_keys != got_keys:
            problems.append(
                f"表行集合与重算不一致: 缺 {sorted(exp_keys - got_keys)[:5]} 多 {sorted(got_keys - exp_keys)[:5]}"
            )
    for row in trows:
        subset = [
            r for r in runs
            if r.get("scenario") == row.get("scenario") and r.get("method") == row.get("method")
        ]
        try:
            agg = aggregate_runs(subset, row.get("metric", ""))
        except ValueError as exc:
            problems.append(f"重算失败 {row}: {exc}")
            continue
        for key in ("mean", "std", "n"):
            got = row.get(key)
            exp = agg[key]
            if isinstance(exp, float):
                ok = got is not None and np.isclose(float(got), exp, rtol=1e-6, atol=1e-9)
            else:
                ok = got == exp
            if not ok:
                problems.append(
                    f"不一致 {row.get('scenario')}/{row.get('method')}/{row.get('metric')}.{key}: "
                    f"表={got} 重算={exp}"
                )
        if row.get("ci_low") is not None:
            ci = hierarchical_bootstrap_ci(subset, row.get("metric", ""))
            for key, ci_key in (("ci_low", "low"), ("ci_high", "high")):
                got = row.get(key)
                exp = ci[ci_key]
                ok = got is not None and np.isclose(float(got), exp, rtol=1e-6, atol=1e-9)
                if not ok:
                    problems.append(
                        f"不一致 {row.get('scenario')}/{row.get('method')}/{row.get('metric')}.{key}: "
                        f"表={got} 重算={exp}"
                    )
    if problems:
        raise ValueError("；".join(problems))
    return {"ok": True, "cells": len(trows)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="统计检验与汇总报表（stats-001）")
    parser.add_argument("result", help="结果 JSON 路径")
    parser.add_argument("--out", default="", help="表 JSON 输出路径（默认 <result 目录>/stats_table.json）")
    args = parser.parse_args(argv)
    result = json.loads(Path(args.result).read_text(encoding="utf-8"))
    metrics = list(DEFAULT_METRICS)
    table = build_table(result, metrics)
    out = Path(args.out) if args.out else Path(args.result).parent / "stats_table.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    report = verify_consistency(args.result, out, strict=True)
    sig = build_significance_table(result, metrics)
    sig_path = out.parent / "significance_table.json"
    sig_path.write_text(json.dumps(sig, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"统计表写入 {out}（{report['cells']} 行，一致性校验通过）；"
        f"显著性表写入 {sig_path}（{len(sig['rows'])} 组比较）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
