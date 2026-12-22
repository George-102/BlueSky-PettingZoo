"""逐评估种子指标的提取、聚合与一致性校验（stats-001 前置）。

阶段二统计口径要求两级聚合：先在训练种子内对 10 个评估种子取均值（run 级标量），
再跨训练种子聚合；同时需要"按评估种子配对"的 bootstrap CI 与 Wilcoxon 检验。
因此评估结果必须保留逐评估种子的原始指标，不能只保存跨种子的 mean/std。

本模块只做纯函数计算，不涉及引擎与 IO：

- :func:`per_seed_metrics`：把评估记录转成 ``{指标: [每个评估种子的值]}``；
- :func:`aggregate_metrics`：按与 ``runner._metrics_summary`` 相同的形式重算 mean/std；
- :func:`compare_metrics`：比较已存档均值与重算均值，用于回填前的自检。
"""
from __future__ import annotations

import statistics
from typing import Any

from bluesky_pettingzoo.core.types import EpisodeRecord

# 墙钟类指标不可跨 run 比较（墙钟吞吐本质上不可复现），不进入逐种子表。
UNSTABLE_KEYS: tuple[str, ...] = ("wall_time", "env_steps_per_sec")


def per_seed_metrics(
    records: list[EpisodeRecord], seeds: list[int]
) -> dict[str, list[float]]:
    """把评估记录转成 ``{指标: [每个评估种子的值]}``，顺序与 ``seeds`` 一致。

    只有在所有评估种子上都存在的指标才会被写入，避免出现长度不一致的列。
    """
    by_seed = {int(rec.seed): rec.metrics for rec in records}
    keys: list[str] = []
    for rec in records:
        for key in rec.metrics:
            if key not in keys:
                keys.append(key)
    out: dict[str, list[float]] = {}
    for key in keys:
        if key in UNSTABLE_KEYS:
            continue
        values: list[float] = []
        for seed in seeds:
            metrics = by_seed.get(int(seed))
            if metrics is None or key not in metrics:
                break
            values.append(float(metrics[key]))
        if len(values) == len(seeds):
            out[key] = values
    return out


def aggregate_metrics(per_seed: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    """按与 ``runner._metrics_summary`` 相同的形式重算 mean/std。"""
    out: dict[str, dict[str, float]] = {}
    for key, values in per_seed.items():
        if key in UNSTABLE_KEYS:
            continue
        mean = float(sum(values) / len(values))
        std = float(statistics.stdev(values)) if len(values) > 1 else 0.0
        out[key] = {"mean": mean, "std": std}
    return out


def compare_metrics(
    stored: dict[str, Any], recomputed: dict[str, dict[str, float]], tolerance: float
) -> dict[str, Any]:
    """比较已存档均值与重算均值，返回最大偏差与不一致的指标列表。"""
    diffs: dict[str, float] = {}
    for key, ref in stored.items():
        if key not in recomputed or not isinstance(ref, dict):
            continue
        new = recomputed[key]
        diffs[key] = abs(float(ref["mean"]) - float(new["mean"]))
    worst = max(diffs.values()) if diffs else 0.0
    bad = sorted(k for k, v in diffs.items() if v > tolerance)
    return {"max_abs_diff": worst, "mismatched": bad, "diffs": diffs}


def relative_gap(fake: list[float], real: list[float]) -> float:
    """相对落差：fake 口径相对 real 口径的相对差（real 的量纲基准）。"""
    if not real:
        return 0.0
    base = float(sum(real) / len(real))
    if abs(base) < 1e-12:
        return 0.0
    fake_mean = float(sum(fake) / len(fake))
    return (fake_mean - base) / abs(base)
