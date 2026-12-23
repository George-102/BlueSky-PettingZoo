"""E7 泛化实验（exp-007）：跨种子 / 密度 / 决策间隔 / 几何扰动的退化扫描。

口径（对应计划 §5.3 与 exp-007 DoD）
------------------------------------
- 参考基线（``reference``）：同一训练配置（训练密度、训练决策间隔、训练难度、jitter_scale=1），
  在与变体相同的评估种子上评估，保证变体与参考是配对比较；
- 四个维度：
  1. ``unseen_seeds``：未见评估种子 ``10..19``（训练/调参从未使用），相对主参考（训练配置在
     ``eval_seeds`` 上）计算退化；
  2. ``density``：``n_aircraft ∈ {2,4,6,8,12}``；主表只含 IPPO/Rule/Random，MAPPO 单列并标注
     ``state_dim_mismatch`` 与处理方式（Actor 仅用局部观测，与 N 无关；集中式 Critic 的
     1+13N 输入维度只在训练期使用，评估 argmax 不走 Critic）；
  3. ``decision_interval``：``{1,5,10} s``；跨决策间隔的 ``episode_return`` 绝对值不可直接比较；
  4. ``geometry``：``jitter_scale ∈ {2.0, 3.0}``，对场景 randomize 抖动幅度统一放大
     （基准幅度：进入时间 ±0.4 s、速度 ±2%、高度 ±10 m、航路旋转 ±2°），三场景均真实生效。
- ``degradation_pct`` 统一 **正数=性能退化、负数=改善**（按指标方向换算），``change_pct`` 为原始带符号变化百分比；
  退化百分比表（CSV/JSON）与热力图全部从 ``results/e7_generalization.json`` 同源生成。
"""
from __future__ import annotations

import argparse
import csv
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

# higher_better：数值越大越好；lower_better：数值越小越好。用于把带符号变化换算成“正=退化”。
METRIC_DIRECTIONS: dict[str, str] = {
    "task_completion_rate": "higher_better",
    "episode_return": "higher_better",
    "min_separation_h": "higher_better",
    "collision_count": "lower_better",
    "los_count": "lower_better",
    "conflict_rate": "lower_better",
    "avg_flight_time": "lower_better",
}

CROSS_INTERVAL_NOTE = (
    "跨决策间隔的 episode_return 绝对值不可直接比较（决策步数与奖励累计口径不同）"
)
MAPPO_STATE_DIM_HANDLING = (
    "MAPPO 集中式 Critic 输入维度为 1+13*N_train，变体下为 1+13*N_eval；"
    "评估只使用 Actor 的确定性 argmax 动作（Actor 观测维度固定为 own13+K*11，不随 N 变化），"
    "不使用 Critic 前向，因此无需 padding 或截断"
)
DEGRADATION_CONVENTION = (
    "degradation_pct 正数=性能退化、负数=性能改善（按各指标方向换算）；"
    "change_pct 为指标数值 (v-ref)/|ref|*100 的原始带符号变化；ref=0 时两者均为 null"
)
GEOMETRY_AMPLITUDES: dict[str, Any] = {
    "base_half_width": {
        "entry_time_s": 0.4,
        "speed_rel": 0.02,
        "altitude_m": 10.0,
        "route_rotation_deg": 2.0,
    },
    "note": "jitter_scale=k 将上述基准 randomize 半宽统一乘以 k（k=1.0 为训练/参考配置）",
}


def degradation_pct(value: float, reference: float) -> float | None:
    """指标数值的带符号相对变化百分比 ``(value-ref)/|ref|*100``。"""
    if abs(reference) < 1e-12:
        return None
    return (value - reference) / abs(reference) * 100.0


def metric_degradation_pct(metric: str, value: float, reference: float) -> float | None:
    """方向感知的退化百分比：正数表示性能退化，负数表示改善。"""
    raw = degradation_pct(value, reference)
    if raw is None:
        return None
    direction = METRIC_DIRECTIONS.get(metric, "higher_better")
    return -raw if direction == "higher_better" else raw


def variant_config(
    base_cfg: dict[str, Any],
    *,
    n_aircraft: int | None = None,
    decision_interval: float | None = None,
    difficulty: str | None = None,
    jitter_scale: float | None = None,
) -> dict[str, Any]:
    """在训练配置上叠加一个泛化变体（不修改原配置）。"""
    cfg = json.loads(json.dumps(base_cfg))
    if n_aircraft is not None:
        cfg["scenario"]["n_aircraft"] = int(n_aircraft)
    if difficulty is not None:
        cfg["scenario"]["difficulty"] = str(difficulty)
    if jitter_scale is not None:
        cfg["scenario"]["jitter_scale"] = float(jitter_scale)
    if decision_interval is not None:
        cfg.setdefault("simulation", {})["decision_interval"] = float(decision_interval)
    return cfg


def build_variants(
    base_cfg: dict[str, Any],
    train_n: int,
    densities: list[int],
    intervals: list[float],
    difficulties: list[str],
    jitter_scales: list[float] | tuple[float, ...] = (),
) -> list[dict[str, Any]]:
    """构造变体清单（reference 始终排第一；与训练配置完全相同的档位不重复列出）。"""
    train_di = float(base_cfg.get("simulation", {}).get("decision_interval", 5.0))
    train_diff = str(base_cfg["scenario"].get("difficulty", "easy"))
    train_js = float(base_cfg.get("scenario", {}).get("jitter_scale", 1.0))
    variants: list[dict[str, Any]] = [
        {
            "dimension": "reference",
            "level": "train_config",
            "n_aircraft": int(train_n),
            "decision_interval": train_di,
            "difficulty": train_diff,
            "jitter_scale": train_js,
        }
    ]
    for n in densities:
        if int(n) == int(train_n):
            continue
        variants.append(
            {
                "dimension": "density",
                "level": f"n={int(n)}",
                "n_aircraft": int(n),
                "decision_interval": train_di,
                "difficulty": train_diff,
                "jitter_scale": train_js,
            }
        )
    for di in intervals:
        if abs(float(di) - train_di) < 1e-9:
            continue
        variants.append(
            {
                "dimension": "decision_interval",
                "level": f"dt={float(di)}",
                "n_aircraft": int(train_n),
                "decision_interval": float(di),
                "difficulty": train_diff,
                "jitter_scale": train_js,
            }
        )
    for diff in difficulties:
        if diff == train_diff:
            continue
        variants.append(
            {
                "dimension": "geometry",
                "level": f"difficulty={diff}",
                "n_aircraft": int(train_n),
                "decision_interval": train_di,
                "difficulty": str(diff),
                "jitter_scale": train_js,
            }
        )
    for js in jitter_scales:
        if abs(float(js) - train_js) < 1e-9:
            continue
        variants.append(
            {
                "dimension": "geometry",
                "level": f"jitter_scale={float(js)}",
                "n_aircraft": int(train_n),
                "decision_interval": train_di,
                "difficulty": train_diff,
                "jitter_scale": float(js),
            }
        )
    return variants


def _fill_degradation(metrics: dict[str, Any], ref_metrics: dict[str, Any]) -> dict[str, Any]:
    deg: dict[str, Any] = {}
    chg: dict[str, Any] = {}
    for metric, payload in metrics.items():
        ref = ref_metrics.get(metric)
        ref_mean = float(ref["mean"]) if ref else 0.0
        val_mean = float(payload["mean"])
        deg[metric] = metric_degradation_pct(metric, val_mean, ref_mean)
        chg[metric] = degradation_pct(val_mean, ref_mean)
    return deg, chg


def decorate_combo(combo: dict[str, Any]) -> dict[str, Any]:
    """为一个组合的变体补齐退化百分比、状态维度标注与口径说明（纯函数）。"""
    method = combo["method"]
    train_n = int(combo["train_n_aircraft"])
    variants_in = combo.get("variants", [])
    ref_item = next((v for v in variants_in if v["dimension"] == "reference"), None)
    ref_metrics = ref_item["metrics"] if ref_item else {}

    out_variants: list[dict[str, Any]] = []
    for item_in in variants_in:
        item = dict(item_in)
        n_eval = int(item["n_aircraft"])
        item.setdefault("state_dim_train", 1 + 13 * train_n)
        item.setdefault("state_dim_eval", 1 + 13 * n_eval)
        deg, chg = _fill_degradation(item.get("metrics", {}), ref_metrics)
        if item["dimension"] == "reference":
            deg = {k: 0.0 for k in deg}
            chg = {k: 0.0 for k in chg}
        item["degradation_pct"] = deg
        item["change_pct"] = chg
        mismatch = bool(
            method == "mappo"
            and item["dimension"] == "density"
            and int(item["state_dim_eval"]) != int(item["state_dim_train"])
        )
        item["state_dim_mismatch"] = mismatch
        if item["dimension"] == "density" and method == "mappo":
            item["handling"] = MAPPO_STATE_DIM_HANDLING
            if mismatch:
                item["state_dim_note"] = MAPPO_STATE_DIM_HANDLING
        else:
            item.setdefault("handling", "")
        item["comparability_note"] = (
            CROSS_INTERVAL_NOTE if item["dimension"] == "decision_interval" else ""
        )
        out_variants.append(item)
    out = dict(combo)
    out["variants"] = out_variants
    return out


def _flat_row(
    combo: dict[str, Any],
    item: dict[str, Any],
    *,
    dimension: str,
    level: str,
    eval_seeds: list[int],
) -> dict[str, Any]:
    return {
        "scenario": combo["scenario"],
        "method": combo["method"],
        "train_seed": combo["seed"],
        "dimension": dimension,
        "level": level,
        "n_aircraft": int(item["n_aircraft"]),
        "decision_interval": float(item["decision_interval"]),
        "difficulty": item["difficulty"],
        "jitter_scale": float(item.get("jitter_scale", 1.0)),
        "eval_seeds": list(eval_seeds),
        "train_n_aircraft": int(combo["train_n_aircraft"]),
        "train_decision_interval": float(combo["train_decision_interval"]),
        "state_dim_train": int(item["state_dim_train"]),
        "state_dim_eval": int(item["state_dim_eval"]),
        "state_dim_mismatch": bool(item.get("state_dim_mismatch", False)),
        "handling": item.get("handling", ""),
        "comparability_note": item.get("comparability_note", ""),
        "metrics": item["metrics"],
        "degradation_pct": item["degradation_pct"],
        "change_pct": item.get("change_pct", {}),
    }


def rows_from_combo(combo: dict[str, Any], eval_seeds: list[int]) -> list[dict[str, Any]]:
    """把已 decorate 的组合展开为扁平结果行。"""
    return [
        _flat_row(combo, item, dimension=item["dimension"], level=item["level"], eval_seeds=eval_seeds)
        for item in combo.get("variants", [])
    ]


def make_unseen_row(
    unseen_combo: dict[str, Any],
    reference_metrics: dict[str, Any],
    eval_seeds: list[int],
    unseen_seeds: list[int],
) -> dict[str, Any]:
    """构造 unseen_seeds 行：指标来自未见种子，退化相对主参考（训练配置在 eval_seeds 上）。"""
    decorated = decorate_combo(unseen_combo)
    ref_item = next(
        (v for v in decorated.get("variants", []) if v["dimension"] == "reference"),
        None,
    )
    if ref_item is None:
        raise ValueError(f"unseen 组合缺少 reference 变体: {unseen_combo.get('scenario')}/{unseen_combo.get('method')}")
    deg, chg = _fill_degradation(ref_item["metrics"], reference_metrics)
    row = _flat_row(
        decorated,
        {**ref_item, "degradation_pct": deg, "change_pct": chg, "comparability_note": ""},
        dimension="unseen_seeds",
        level=f"seeds={list(unseen_seeds)}",
        eval_seeds=list(unseen_seeds),
    )
    row["reference_eval_seeds"] = list(eval_seeds)
    return row


def _fill_reference_entry(row: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    out = json.loads(json.dumps(row))
    out.update(overrides)
    out["from_reference"] = True
    out["degradation_pct"] = {
        k: (0.0 if v is not None else None) for k, v in row.get("degradation_pct", {}).items()
    }
    out["change_pct"] = {
        k: (0.0 if v is not None else None) for k, v in row.get("change_pct", {}).items()
    }
    return out


def build_summary_tables(
    rows: list[dict[str, Any]],
    *,
    densities: list[int],
    intervals: list[float],
) -> dict[str, Any]:
    """构建密度主表（仅 IPPO/Rule/Random）、MAPPO 密度分表、决策间隔表与未见种子表。"""
    combos = sorted({(r["scenario"], r["method"], int(r["train_seed"])) for r in rows})
    ref_map = {
        (r["scenario"], r["method"], int(r["train_seed"])): r
        for r in rows
        if r["dimension"] == "reference"
    }
    density_map = {
        (r["scenario"], r["method"], int(r["train_seed"]), int(r["n_aircraft"])): r
        for r in rows
        if r["dimension"] == "density"
    }
    interval_map = {
        (r["scenario"], r["method"], int(r["train_seed"]), float(r["decision_interval"])): r
        for r in rows
        if r["dimension"] == "decision_interval"
    }

    def _density_row(sc: str, m: str, ts: int, n: int, ref_fallback_only: bool) -> dict[str, Any] | None:
        hit = density_map.get((sc, m, ts, int(n)))
        if hit is not None:
            out = json.loads(json.dumps(hit))
            out["from_reference"] = False
            return out
        ref = ref_map.get((sc, m, ts))
        if ref is not None and int(ref["n_aircraft"]) == int(n):
            return _fill_reference_entry(ref, n_aircraft=int(n), level=f"n={int(n)}")
        return None if ref_fallback_only else None

    density_main: list[dict[str, Any]] = []
    density_mappo: list[dict[str, Any]] = []
    for sc, m, ts in combos:
        for n in densities:
            if m in ("ippo", "rule", "random"):
                entry = _density_row(sc, m, ts, int(n), True)
                if entry is not None:
                    density_main.append(entry)
            elif m == "mappo":
                entry = _density_row(sc, m, ts, int(n), True)
                if entry is not None:
                    entry["state_dim_mismatch"] = bool(entry.get("state_dim_mismatch", False))
                    entry["handling"] = entry.get("handling") or MAPPO_STATE_DIM_HANDLING
                    density_mappo.append(entry)

    interval_table: list[dict[str, Any]] = []
    for sc, m, ts in combos:
        ref = ref_map.get((sc, m, ts))
        for di in intervals:
            hit = interval_map.get((sc, m, ts, float(di)))
            if hit is not None:
                entry = json.loads(json.dumps(hit))
                entry["from_reference"] = False
            elif ref is not None and abs(float(ref["decision_interval"]) - float(di)) < 1e-9:
                entry = _fill_reference_entry(ref, level=f"dt={float(di)}", decision_interval=float(di))
                entry["comparability_note"] = CROSS_INTERVAL_NOTE
            else:
                continue
            entry["comparability_note"] = CROSS_INTERVAL_NOTE
            interval_table.append(entry)

    unseen_table = [
        json.loads(json.dumps(r)) for r in rows if r["dimension"] == "unseen_seeds"
    ]
    return {
        "density_main_table": density_main,
        "density_mappo_table": density_mappo,
        "interval_table": interval_table,
        "unseen_seed_table": unseen_table,
    }


CSV_COLUMNS = (
    "source_table",
    "scenario",
    "method",
    "train_seed",
    "dimension",
    "level",
    "n_aircraft",
    "decision_interval",
    "jitter_scale",
    "eval_seeds",
    "state_dim_mismatch",
    "from_reference",
) + tuple(f"deg_{m}" for m in REPORT_METRICS) + (
    "comparability_note",
    "handling",
)


def write_e7_tables(summary: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    """把退化百分比表写成 CSV 与 JSON（CSV 数字直接格式化自 JSON 的 degradation_pct）。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = summary["tables"]
    json_path = out / "e7_degradation.json"
    csv_path = out / "e7_degradation.csv"
    atomic_write_json(json_path, tables)

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for tname in (
            "density_main_table",
            "density_mappo_table",
            "interval_table",
            "unseen_seed_table",
        ):
            for r in tables.get(tname, []):
                deg = r.get("degradation_pct", {})
                writer.writerow(
                    [
                        tname,
                        r["scenario"],
                        r["method"],
                        r["train_seed"],
                        r["dimension"],
                        r["level"],
                        r["n_aircraft"],
                        r["decision_interval"],
                        r.get("jitter_scale", 1.0),
                        json.dumps(r["eval_seeds"]),
                        int(bool(r.get("state_dim_mismatch", False))),
                        int(bool(r.get("from_reference", False))),
                    ]
                    + ["" if deg.get(m) is None else f"{float(deg[m]):.6f}" for m in REPORT_METRICS]
                    + [r.get("comparability_note", ""), r.get("handling", "")]
                )
    return {"csv": str(csv_path), "json": str(json_path)}


def unseen_seeds_label(r: dict[str, Any]) -> str:
    ev = r.get("eval_seeds") or []
    return f"{min(ev)}–{max(ev)}" if ev else "unseen"


def write_e7_heatmap(summary: dict[str, Any], out_path: str | Path, metric: str = "task_completion_rate") -> str:
    """由 summary JSON 内容绘制 2×2 分维度退化热力图（红=退化，绿=改善）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("density_main_table", "Density (main table: IPPO/Rule/Random)"),
        ("density_mappo_table", "Density (MAPPO, separate; Actor-only eval)"),
        ("interval_table", "Decision interval"),
        ("unseen_seed_table", "Unseen eval seeds"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0), constrained_layout=True)
    for ax, (tkey, title) in zip(axes.ravel(), panels, strict=True):
        entries = (summary.get("tables") or {}).get(tkey, [])
        row_labels: list[str] = []
        col_labels: list[str] = []
        cell: dict[tuple[str, str], float] = {}
        for r in entries:
            if r["dimension"] == "reference" and tkey not in ("density_main_table", "interval_table"):
                continue
            rk = f"{r['scenario']}/{r['method']}"
            ck = str(r["level"])
            if ck.startswith("jitter_scale="):
                ck = ck.replace("jitter_scale=", "jitter=")
            elif ck.startswith("seeds="):
                ck = f"seeds {unseen_seeds_label(r)}"
            if rk not in row_labels:
                row_labels.append(rk)
            if ck not in col_labels:
                col_labels.append(ck)
            v = r.get("degradation_pct", {}).get(metric)
            if v is not None:
                cell[(rk, ck)] = float(v)
        if not row_labels or not col_labels:
            ax.set_visible(False)
            continue
        matrix = np.array(
            [[cell.get((rk, ck), np.nan) for ck in col_labels] for rk in row_labels],
            dtype=float,
        )
        def _sort_col(c: str) -> tuple[int, float | str]:
            if c.startswith("n="):
                return (0, float(c[2:]))
            if c.startswith("dt="):
                return (0, float(c[3:]))
            if c.startswith("jitter="):
                return (0, float(c[7:]))
            return (1, c)

        col_labels.sort(key=_sort_col)
        im = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto", vmin=-50.0, vmax=50.0)
        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=7)
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=7)
        for i in range(len(row_labels)):
            for j in range(len(col_labels)):
                val = matrix[i, j]
                if np.isnan(val):
                    continue
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=6)
        ax.set_title(title, fontsize=9)
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.set_label("degradation %", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"E7 generalization: {metric} degradation % (red = worse, green = better)", fontsize=12)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Creation Time": None})
    plt.close(fig)
    return str(path)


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
                "train_n_aircraft": train_n,
                "train_decision_interval": float(base_cfg.get("simulation", {}).get("decision_interval", 5.0)),
                "train_difficulty": str(base_cfg["scenario"].get("difficulty", "easy")),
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
        jitter_scales=[float(x) for x in payload.get("jitter_scales", [])],
    )
    if payload.get("only_reference"):
        variants = variants[:1]
    results: list[dict[str, Any]] = []
    try:
        for variant in variants:
            cfg = variant_config(
                base_cfg,
                n_aircraft=variant["n_aircraft"],
                decision_interval=variant["decision_interval"],
                difficulty=variant["difficulty"],
                jitter_scale=variant.get("jitter_scale", 1.0),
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
                    "state_dim_eval": 1 + 13 * int(variant["n_aircraft"]),
                    "state_dim_train": 1 + 13 * train_n,
                    "metrics": metrics,
                }
            )
    finally:
        if trainer_env is not None:
            trainer_env.close()

    raw = {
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
    return decorate_combo(raw)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="E7 泛化实验：跨种子/密度/决策间隔/几何扰动退化扫描")
    parser.add_argument("--protocol", required=True, help="训练协议 YAML（Tier B）")
    parser.add_argument("--run-root", default="results", help="运行根目录")
    parser.add_argument("--out", default="results/e7_generalization.json", help="结果 JSON 路径")
    parser.add_argument("--tables-dir", default="results/tables", help="退化百分比表输出目录")
    parser.add_argument("--figures-dir", default="figures", help="热力图输出目录")
    parser.add_argument("--skip-figures", action="store_true", help="跳过热力图生成（测试用）")
    parser.add_argument("--device", default="cpu", help="评估前向设备")
    parser.add_argument("--workers", type=int, default=8, help="并发评估进程数")
    parser.add_argument("--train-seeds", default="0", help="逗号分隔的训练种子（泛化扫描用）")
    parser.add_argument("--eval-seeds", default="", help="变体评估种子（默认取协议 eval_seeds）")
    parser.add_argument("--unseen-seeds", default="10,11,12,13,14,15,16,17,18,19", help="未见评估种子")
    parser.add_argument("--densities", default="2,4,6,8,12", help="密度维度取值")
    parser.add_argument("--intervals", default="1,5,10", help="决策间隔维度取值（秒）")
    parser.add_argument("--difficulties", default="", help="可选 difficulty 取值（默认关闭，几何扰动用 jitter_scale）")
    parser.add_argument("--jitter-scales", default="2.0,3.0", help="几何扰动 jitter_scale 取值")
    parser.add_argument("--scenarios", default="", help="逗号分隔的场景过滤")
    parser.add_argument("--methods", default="ippo,mappo,rule,random", help="逗号分隔的方法过滤")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    protocol = load_protocol(args.protocol)
    train_seeds = [int(s) for s in args.train_seeds.split(",") if s.strip()]
    eval_seeds = (
        [int(s) for s in args.eval_seeds.split(",") if s.strip()]
        if args.eval_seeds.strip()
        else list(protocol.eval_seeds)
    )
    unseen_seeds = [int(s) for s in args.unseen_seeds.split(",") if s.strip()]
    densities = [int(x) for x in args.densities.split(",") if x.strip()]
    intervals = [float(x) for x in args.intervals.split(",") if x.strip()]
    difficulties = [d for d in args.difficulties.split(",") if d.strip()]
    jitter_scales = [float(x) for x in args.jitter_scales.split(",") if x.strip()]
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
                "densities": densities,
                "intervals": intervals,
                "difficulties": difficulties,
                "jitter_scales": jitter_scales,
            }
        )

    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            combos = list(pool.map(evaluate_combo, tasks))
    else:
        combos = [evaluate_combo(task) for task in tasks]

    # 未见评估种子只评估 reference 变体（训练配置在未见种子上的表现），再相对主参考计算退化
    unseen_tasks = [dict(task, eval_seeds=unseen_seeds, only_reference=True) for task in tasks]
    if args.workers > 1 and len(unseen_tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            unseen_combos = list(pool.map(evaluate_combo, unseen_tasks))
    else:
        unseen_combos = [evaluate_combo(task) for task in unseen_tasks]

    bad = [c for c in combos if c.get("status") != "ok"] + [
        c for c in unseen_combos if c.get("status") != "ok"
    ]
    if bad:
        print(
            json.dumps(
                {
                    "status": "incomplete",
                    "bad_combos": [
                        {"scenario": b["scenario"], "method": b["method"], "status": b.get("status")}
                        for b in bad
                    ],
                },
                ensure_ascii=False,
            )
        )
        return 1

    ref_lookup = {
        (c["scenario"], c["method"]): c["variants"][0]["metrics"] for c in combos
    }
    rows: list[dict[str, Any]] = []
    for combo in combos:
        rows.extend(rows_from_combo(combo, eval_seeds))
    for uc in unseen_combos:
        rows.append(
            make_unseen_row(
                uc,
                ref_lookup[(uc["scenario"], uc["method"])],
                eval_seeds,
                unseen_seeds,
            )
        )

    tables = build_summary_tables(rows, densities=densities, intervals=intervals)
    summary = {
        "status": "ok",
        "protocol": args.protocol,
        "protocol_sha256": protocol.sha256(),
        "run_root": args.run_root,
        "eval_engine": protocol.engine,
        "train_seeds": train_seeds,
        "eval_seeds": eval_seeds,
        "unseen_eval_seeds": unseen_seeds,
        "densities": densities,
        "intervals": intervals,
        "difficulties": difficulties,
        "jitter_scales": jitter_scales,
        "metric_directions": METRIC_DIRECTIONS,
        "degradation_convention": DEGRADATION_CONVENTION,
        "cross_interval_note": CROSS_INTERVAL_NOTE,
        "mappo_state_dim_handling": MAPPO_STATE_DIM_HANDLING,
        "geometry_amplitudes": GEOMETRY_AMPLITUDES,
        "limits": {
            "descriptive_only": True,
            "note": (
                "泛化扫描为描述性退化分析，默认单训练种子（train_seeds 见上）+ 协议评估种子，"
                "不做显著性推断；跨决策间隔 episode_return 绝对值不可直接比较"
            ),
        },
        "rows": rows,
        "tables": tables,
    }
    atomic_write_json(Path(args.out), summary)
    written = write_e7_tables(summary, args.tables_dir)
    heatmaps: list[str] = []
    if not args.skip_figures:
        heatmaps.append(
            write_e7_heatmap(
                summary, Path(args.figures_dir) / "fig_generalization_heatmap.png"
            )
        )
    print(
        json.dumps(
            {
                "out": args.out,
                "tables": written,
                "heatmaps": heatmaps,
                "rows": len(rows),
                "unseen_rows": sum(1 for r in rows if r["dimension"] == "unseen_seeds"),
                "density_main_rows": len(tables["density_main_table"]),
                "density_mappo_rows": len(tables["density_mappo_table"]),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
