"""paper-002：从 results/*.json 构建论文附加结果表并生成全字母 LaTeX 数字宏。

覆盖 E3 性能（复测与初测）、v0.1.0 FakeEngine E4 对照、E4 显著性关键比较、
E7 四维泛化（密度 / 决策间隔 / 未见评估种子 / 几何扰动）、E8-a/b 运动学保真度、
E8-c sim-to-real 迁移与确定性/重放摘要。

设计约束：
- 纯函数、确定性：同一组输入 JSON 产生逐字节相同的 ``paper_extra_tables.json``；
  不写入墙钟时间等不可复现字段。
- 所有宏名形如 ``Bpz`` 加纯英文字母（不含数字，避免 LaTeX 宏名提前终止或一致性正则漏配）。
- 论文表格与正文只引用这些宏；``check_paper_numbers.py`` 在每次构建/校验时
  从原始结果 JSON 重新计算并做精确比对，拒绝篡改或过期数值。
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

SC_WORDS: dict[str, str] = {
    "crossing": "Crossing",
    "merging": "Merging",
    "dense": "Dense",
    "parallel": "Parallel",
}
METHOD_WORDS: dict[str, str] = {
    "ippo": "Ippo",
    "mappo": "Mappo",
    "rule": "Rule",
    "random": "Random",
}
WORD_MAP: dict[int, str] = {
    0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six",
    7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten", 12: "Twelve", 20: "Twenty",
    50: "Fifty", 100: "Hundred",
}
SIG_METRICS_ALL = (
    "task_completion_rate", "episode_return", "collision_count", "los_count",
    "conflict_rate", "avg_flight_time", "min_separation_h",
)


def num_word(value: float | int) -> str:
    v = float(value)
    if v != int(v) or int(v) not in WORD_MAP:
        raise ValueError(f"无对应英文词的数字（需扩展 WORD_MAP）: {value!r}")
    return WORD_MAP[int(v)]


FORMAL_WORDS: dict[float, str] = {
    0.0: "Zero", 0.5: "Half", 1.0: "One", 5.0: "Five", 10.0: "Ten",
}


def formal_word(value: float) -> str:
    if float(value) not in FORMAL_WORDS:
        raise ValueError(f"E12 消融点无对应英文词: {value!r}")
    return FORMAL_WORDS[float(value)]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"缺少结果文件: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _e7_pick(rows: list[dict[str, Any]], *, scenario: str, method: str, **match: float) -> dict[str, Any]:
    hits = [
        r for r in rows
        if r.get("scenario") == scenario
        and r.get("method") == method
        and all(float(r.get(k, -1)) == float(v) for k, v in match.items())
    ]
    if len(hits) != 1:
        raise ValueError(f"E7 行匹配失败（期望唯一 1 条，实得 {len(hits)}）: {scenario}/{method} {match}")
    return hits[0]


def _compact_e7_row(row: dict[str, Any]) -> dict[str, Any]:
    deg = (row.get("degradation_pct") or {}).get("task_completion_rate")
    return {
        "comp_mean": float(row["metrics"]["task_completion_rate"]["mean"]),
        "los_mean": float(row["metrics"]["los_count"]["mean"]),
        "deg_comp_pct": float(deg) if deg is not None else None,
        "state_dim_mismatch": bool(row.get("state_dim_mismatch", False)),
    }


def build_extra_tables(results_dir: str | Path) -> dict[str, Any]:
    """从原始结果 JSON 构建附加统计表（纯确定性，不写时间戳）。"""
    rdir = Path(results_dir)

    # ---- E3 性能：exp-010 复测 + 初测 ----
    e3r = _read_json(rdir / "e3_perf_real.json")
    e3i = _read_json(rdir / "e3_perf.json")
    recheck_cases = sorted(e3r["cases"], key=lambda c: int(c["n_aircraft"]))
    initial_cases = sorted(e3i["cases"], key=lambda c: int(c["n_aircraft"]))
    recheck_vals = [float(c["env_steps_per_sec"]) for c in recheck_cases]
    initial_vals = [float(c["env_steps_per_sec"]) for c in initial_cases]
    e3 = {
        "recheck_steps": int(e3r.get("steps", 0)),
        "recheck_cases": [
            {
                "n_aircraft": int(c["n_aircraft"]),
                "env_steps_per_sec": float(c["env_steps_per_sec"]),
                "sim_steps_per_sec": float(c["sim_steps_per_sec"]),
                "latency_ms_p50": float(c["latency_ms_p50"]),
                "latency_ms_p95": float(c["latency_ms_p95"]),
            }
            for c in recheck_cases
        ],
        "recheck_env_sps_min": min(recheck_vals),
        "recheck_env_sps_max": max(recheck_vals),
        "initial_steps": int(e3i.get("steps", 0)),
        "initial_cases": [
            {"n_aircraft": int(c["n_aircraft"]), "env_steps_per_sec": float(c["env_steps_per_sec"])}
            for c in initial_cases
        ],
        "initial_env_sps_min": min(initial_vals),
        "initial_env_sps_max": max(initial_vals),
    }

    # ---- v0.1.0 FakeEngine E4 对照（跨训练种子对 run 均值取平均）----
    e4f = _read_json(rdir / "e4_marl.json")
    frows = []
    for sc in ("crossing", "merging", "dense"):
        for me in ("ippo", "mappo", "rule", "random"):
            sub = [
                r for r in e4f.get("runs", [])
                if r.get("scenario") == sc and r.get("method") == me and r.get("metrics")
            ]
            if not sub:
                continue
            comps = [float(r["metrics"]["task_completion_rate"]["mean"]) for r in sub]
            rets = [float(r["metrics"]["episode_return"]["mean"]) for r in sub]
            frows.append({
                "scenario": sc, "method": me, "n_train_seeds": len(sub),
                "comp_mean": fmean(comps), "return_mean": fmean(rets),
            })
    fake_e4 = {
        "n_train_seeds_max": max((int(r["n_train_seeds"]) for r in frows), default=0),
        "rows": frows,
    }

    # ---- E4 显著性关键比较（train_seed 配对）----
    sig_raw = _read_json(rdir / "tables" / "significance_table.json")
    srows = list(sig_raw.get("rows", []))
    key_comps: list[dict[str, Any]] = []
    for sc in ("crossing", "merging", "dense"):
        for tag, a, b, metric in (
            ("ippo_mappo_comp", "ippo", "mappo", "task_completion_rate"),
            ("ippo_mappo_ret", "ippo", "mappo", "episode_return"),
            ("ippo_rule_comp", "ippo", "rule", "task_completion_rate"),
        ):
            hits = [
                r for r in srows
                if r.get("scenario") == sc and r.get("metric") == metric
                and r.get("a") == a and r.get("b") == b
            ]
            if len(hits) != 1:
                raise ValueError(f"显著性表未找到唯一配对行: {sc} {a}-{b} {metric} (hits={len(hits)})")
            r = hits[0]
            key_comps.append({
                "key": f"{sc}.{tag}", "scenario": sc, "tag": tag,
                "a": a, "b": b, "metric": metric, "n_pairs": int(r["n_pairs"]),
                "mean_diff": float(r["mean_diff"]),
                "direction_adjusted_mean_diff": float(r["direction_adjusted_mean_diff"]),
                "ci_low": float(r["ci_low"]), "ci_high": float(r["ci_high"]),
                "p_raw": float(r["p_raw"]), "p_holm": float(r["p_holm"]),
                "cliffs_delta": float(r["cliffs_delta"]),
                "significant": bool(r["significant"]), "favors": str(r["favors"]),
            })
    p_raws = [float(r["p_raw"]) for r in srows]
    sig = {
        "total_comparisons": len(srows),
        "significant_count": sum(1 for r in srows if r.get("significant")),
        "min_p_raw": min(p_raws) if p_raws else None,
        "pairing_unit": str(sig_raw.get("pairing_unit", "train_seed")),
        "key_comparisons": key_comps,
    }

    # ---- E7 泛化 ----
    e7 = _read_json(rdir / "e7_generalization.json")
    t = e7.get("tables") or {}
    dens_pool = list(t.get("density_main_table", [])) + list(t.get("density_mappo_table", []))
    interval_pool = list(t.get("interval_table", []))
    unseen_pool = list(t.get("unseen_seed_table", []))
    geo_pool = [r for r in e7.get("rows", []) if r.get("dimension") == "geometry"]
    # 防御重复 geometry 行：按 (scenario, method, jitter_scale) 去重并校验一致
    geo_dedup: dict[tuple[str, str, float], dict[str, Any]] = {}
    for r in geo_pool:
        k = (str(r["scenario"]), str(r["method"]), float(r["jitter_scale"]))
        if k in geo_dedup and _compact_e7_row(geo_dedup[k]) != _compact_e7_row(r):
            raise ValueError(f"E7 geometry 存在冲突重复行: {k}")
        geo_dedup[k] = r

    e7_density = []
    for sc in ("crossing", "merging", "dense"):
        for me in ("ippo", "mappo", "rule"):
            for n in (2, 4, 6, 8, 12):
                item = {"scenario": sc, "method": me, "n_aircraft": n}
                item.update(_compact_e7_row(_e7_pick(dens_pool, scenario=sc, method=me, n_aircraft=n)))
                e7_density.append(item)
    e7_interval = []
    for sc in ("crossing", "merging", "dense"):
        for me in ("ippo", "mappo", "rule"):
            for dt in (1.0, 5.0, 10.0):
                item = {"scenario": sc, "method": me, "decision_interval": dt}
                item.update(_compact_e7_row(_e7_pick(interval_pool, scenario=sc, method=me, decision_interval=dt)))
                e7_interval.append(item)
    e7_unseen = []
    for sc in ("crossing", "merging", "dense"):
        for me in ("ippo", "mappo", "rule", "random"):
            item = {"scenario": sc, "method": me}
            item.update(_compact_e7_row(_e7_pick(unseen_pool, scenario=sc, method=me)))
            e7_unseen.append(item)
    e7_geo = []
    for sc in ("crossing", "merging", "dense"):
        for me in ("ippo", "mappo", "rule"):
            for js in (2.0, 3.0):
                item = {"scenario": sc, "method": me, "jitter_scale": js}
                item.update(_compact_e7_row(_e7_pick(list(geo_dedup.values()), scenario=sc, method=me, jitter_scale=js)))
                e7_geo.append(item)
    train_seeds_e7 = list(e7.get("train_seeds") or [0])
    e7_out = {
        "train_seeds": train_seeds_e7,
        "n_train_seeds": len(train_seeds_e7),
        "n_eval_seeds": len(e7.get("eval_seeds") or []),
        "protocol_sha256": str(e7.get("protocol_sha256", "")),
        "density_rows": e7_density,
        "interval_rows": e7_interval,
        "unseen_rows": e7_unseen,
        "geometry_rows": e7_geo,
    }

    # ---- E8-a/b FakeEngine vs 真实 BlueSky ----
    e8raw = _read_json(rdir / "e8_fidelity.json")
    e8_rows = []
    for sc in ("crossing", "merging", "parallel"):
        for iv in (1.0, 5.0, 10.0):
            payload = e8raw["scenarios"][sc]["intervals"][f"{iv:.1f}"]
            corr = payload["reward_term_correlation"]
            err = payload["error"]
            e8_rows.append({
                "scenario": sc, "decision_interval": iv,
                "steps_compared": int(payload["steps_compared"]),
                "x_max_abs": float(err["x"]["max_abs"]),
                "y_max_abs": float(err["y"]["max_abs"]),
                "term_agreement": float(payload["termination_agreement"]),
                "corr_progress": float(corr["progress"]),
                "corr_safety": float(corr["safety"]),
                "corr_efficiency": float(corr["efficiency"]),
            })

    # ---- E8-c sim-to-real ----
    e8c = _read_json(rdir / "e8c_sim2real.json")
    e8c_groups = []
    for sc in ("crossing", "merging", "dense"):
        for me in ("ippo", "mappo"):
            g = e8c["groups"][f"{sc}/{me}"]
            item: dict[str, Any] = {"scenario": sc, "method": me}
            for prefix, mkey in (("comp", "task_completion_rate"), ("ret", "episode_return"), ("los", "los_count")):
                node = g[mkey]
                ci = node.get("abs_gap_ci") or {}
                item[f"{prefix}_sim"] = float(node["sim_trained_mean"])
                item[f"{prefix}_real"] = float(node["real_trained_mean"])
                item[f"{prefix}_abs"] = float(node["abs_gap_mean"])
                item[f"{prefix}_ci_lo"] = float(ci["low"]) if ci.get("low") is not None else None
                item[f"{prefix}_ci_hi"] = float(ci["high"]) if ci.get("high") is not None else None
            e8c_groups.append(item)

    # ---- E5 快速探索性消融（FakeEngine 短预算口径）----
    e5raw = _read_json(rdir / "e5_ablation.json").get("dimensions") or {}
    e5_out: dict[str, Any] = {}
    for dim_key, field in (("neighbor_k", "k"), ("decision_interval", "decision_interval"),
                           ("reward_lambda", "lambda"), ("traffic_density", "n_aircraft")):
        items = []
        for row in sorted(e5raw.get(dim_key, []), key=lambda r: float(r[field])):
            m = row["metrics"]
            items.append({
                "value": float(row[field]),
                "comp_mean": float(m["task_completion_rate"]["mean"]),
                "ret_mean": float(m["episode_return"]["mean"]),
            })
        e5_out[dim_key] = items

    # ---- E2 / 确定性 / 重放 ----
    e2 = _read_json(rdir / "e2_fidelity.json")
    det = _read_json(rdir / "determinism.json")
    replay = _read_json(rdir / "tier_b_replay.json")
    e2_max = 0.0
    for iv_payload in (e2.get("intervals") or {}).values():
        for axis_val in (iv_payload.get("error") or {}).values():
            e2_max = max(e2_max, float(axis_val.get("max_abs", 0.0)))
    replay_xy = max((float(r.get("replay_max_abs_diff_xy", 0.0)) for r in replay.get("runs", [])), default=0.0)

    # ---- E12 正式双维消融（真实引擎 + FakeEngine 同预算对照） ----
    e12_out: dict[str, Any] = {}
    e12_path = rdir / "e12_ablation.json"
    if e12_path.exists():
        e12 = _read_json(e12_path)
        for dim_key, out_key in (("reward_lambda", "lam"), ("decision_interval", "interval")):
            block = e12["dimensions"][dim_key]
            sides: dict[str, Any] = {}
            for side in ("real", "fake"):
                pts = []
                for val_key, by_sm in block["points"][side].items():
                    comps = [float(x["metrics"]["task_completion_rate"]["mean"]) for x in by_sm.values()]
                    colls = [float(x["metrics"]["collision_count"]["mean"]) for x in by_sm.values()]
                    pts.append({
                        "value": float(val_key),
                        "comp_mean": fmean(comps),
                        "collision_max": max(colls),
                    })
                sides[side] = sorted(pts, key=lambda p: p["value"])
            comp_dirs = [
                bool(pair["same_direction"])
                for comp in block["comparisons"].values()
                for metric, pair_list in comp.items()
                if metric == "task_completion_rate"
                for pair in pair_list
            ]
            e12_out[out_key] = {
                "values": [float(v) for v in block["values"]],
                "reference_value": float(block["reference_value"]),
                "sides": sides,
                "same_dir_comp": sum(comp_dirs),
                "total_comp": len(comp_dirs),
            }

    return {
        "e12": e12_out,
        "e3": e3,
        "e5": e5_out,
        "fake_e4": fake_e4,
        "sig": sig,
        "e7": e7_out,
        "e8": {"rows": e8_rows},
        "e8c": {
            "ok": int(e8c.get("ok", 0)), "total": int(e8c.get("total", 0)),
            "real_protocol_sha256": str(e8c.get("real_protocol_sha256", "")),
            "fake_protocol_sha256": str(e8c.get("fake_protocol_sha256", "")),
            "groups": e8c_groups,
        },
        "repro": {
            "e2_max_abs": e2_max,
            "deterministic": bool(det.get("deterministic")),
            "det_scenario_fingerprint": str(det.get("scenario_fingerprint", "")),
            "det_two_run_max_abs_diff": float(det.get("two_run_max_abs_diff", 0.0)),
            "tier_b_replay_all_deterministic": bool(replay.get("all_deterministic")),
            "replay_max_xy_diff": replay_xy,
        },
    }


def _fmt_sci_or_fixed(v: float) -> str:
    if v == 0:
        return "0"
    if abs(v) < 1e-3 or abs(v) >= 1e5:
        return f"{v:.2e}"
    return f"{v:.2f}"


def expected_extra_macro_values(extra: dict[str, Any]) -> dict[str, str]:
    """将附加表映射为纯字母宏名到格式化字符串的映射。"""
    out: dict[str, str] = {}

    def put(name: str, value: str) -> None:
        # 归一化格式化产生的 -0.0 / -0.00（避免论文中出现负零）
        if value.startswith("-") and float(value) == 0.0:
            value = value[1:]
        full = "Bpz" + name
        if not full.startswith("Bpz") or not full[3:].isalpha() or not full[3:].isascii():
            raise ValueError(f"非法附加宏名（Bpz 后必须全 ASCII 字母）: {full}")
        if full in out and out[full] != value:
            raise ValueError(f"附加宏名冲突 {full}: {out[full]} vs {value}")
        out[full] = value

    # E3
    e3 = extra["e3"]
    put("PerfRealSteps", str(int(e3["recheck_steps"])))
    put("PerfInitSteps", str(int(e3["initial_steps"])))
    put("PerfRealEnvSpsMin", f"{e3['recheck_env_sps_min']:.2f}")
    put("PerfRealEnvSpsMax", f"{e3['recheck_env_sps_max']:.2f}")
    put("PerfInitEnvSpsMin", f"{e3['initial_env_sps_min']:.2f}")
    put("PerfInitEnvSpsMax", f"{e3['initial_env_sps_max']:.2f}")
    for c in e3["recheck_cases"]:
        nw = num_word(c["n_aircraft"])
        put(f"PerfRealN{nw}EnvSps", f"{c['env_steps_per_sec']:.2f}")
        put(f"PerfRealN{nw}SimSps", f"{c['sim_steps_per_sec']:.1f}")
        put(f"PerfRealN{nw}PFifty", f"{c['latency_ms_p50']:.1f}")
        put(f"PerfRealN{nw}PNinetyFive", f"{c['latency_ms_p95']:.1f}")
    for c in e3["initial_cases"]:
        put(f"PerfInitN{num_word(c['n_aircraft'])}EnvSps", f"{c['env_steps_per_sec']:.2f}")

    # Fake E4
    put("FakeNTrainSeeds", str(int(extra["fake_e4"]["n_train_seeds_max"])))
    for r in extra["fake_e4"]["rows"]:
        prefix = f"Fake{SC_WORDS[r['scenario']]}{METHOD_WORDS[r['method']]}"
        put(prefix + "CompMean", f"{r['comp_mean']:.3f}")
        put(prefix + "ReturnMean", f"{r['return_mean']:.2f}")

    # 显著性
    sig = extra["sig"]
    put("SigTotalCount", str(int(sig["total_comparisons"])))
    put("SigSignificantCount", str(int(sig["significant_count"])))
    if sig["min_p_raw"] is not None:
        put("SigMinPraw", f"{sig['min_p_raw']:.2f}")
    tag_words = {
        "ippo_mappo_comp": "IppoMappoComp",
        "ippo_mappo_ret": "IppoMappoRet",
        "ippo_rule_comp": "IppoRuleComp",
    }
    for r in sig["key_comparisons"]:
        prefix = f"Sig{SC_WORDS[r['scenario']]}{tag_words[r['tag']]}"
        put(prefix + "Diff", f"{r['mean_diff']:.3f}")
        put(prefix + "CiLo", f"{r['ci_low']:.3f}")
        put(prefix + "CiHi", f"{r['ci_high']:.3f}")
        put(prefix + "Praw", f"{r['p_raw']:.2f}")
        put(prefix + "Pholm", f"{r['p_holm']:.2f}")
        put(prefix + "Delta", f"{r['cliffs_delta']:.3f}")

    # E5 快速消融
    lam_words = {0.0: "Zero", 0.5: "Half", 1.0: "One"}
    e5_prefix_specs = (
        ("neighbor_k", "AbK", None),
        ("decision_interval", "AbDt", None),
        ("reward_lambda", "AbLam", lam_words),
        ("traffic_density", "AbDens", None),
    )
    for dim_key, pfx, custom_words in e5_prefix_specs:
        for item in extra.get("e5", {}).get(dim_key, []):
            w = custom_words[float(item["value"])] if custom_words is not None else num_word(item["value"])
            tag = pfx + w
            put(tag + "Comp", f"{item['comp_mean']:.3f}")
            put(tag + "Ret", f"{item['ret_mean']:.2f}")

    # E7
    e7 = extra["e7"]
    put("GenNTrainSeeds", str(int(e7["n_train_seeds"])))
    put("GenTrainSeedVal", str(int(e7["train_seeds"][0])))
    put("GenNEvalSeeds", str(int(e7["n_eval_seeds"])))
    for r in e7["density_rows"]:
        prefix = f"GenDens{SC_WORDS[r['scenario']]}{METHOD_WORDS[r['method']]}N{num_word(r['n_aircraft'])}"
        put(prefix + "Comp", f"{r['comp_mean']:.3f}")
        put(prefix + "Los", f"{r['los_mean']:.2f}")
        if r["deg_comp_pct"] is not None:
            put(prefix + "DegComp", f"{r['deg_comp_pct']:.1f}")
    for r in e7["interval_rows"]:
        prefix = f"GenInt{SC_WORDS[r['scenario']]}{METHOD_WORDS[r['method']]}Dt{num_word(r['decision_interval'])}"
        put(prefix + "Comp", f"{r['comp_mean']:.3f}")
        put(prefix + "Los", f"{r['los_mean']:.2f}")
    for r in e7["unseen_rows"]:
        prefix = f"GenUnseen{SC_WORDS[r['scenario']]}{METHOD_WORDS[r['method']]}"
        put(prefix + "Comp", f"{r['comp_mean']:.3f}")
        if r["deg_comp_pct"] is not None:
            put(prefix + "DegComp", f"{r['deg_comp_pct']:.1f}")
    for r in e7["geometry_rows"]:
        prefix = f"GenGeo{SC_WORDS[r['scenario']]}{METHOD_WORDS[r['method']]}J{num_word(r['jitter_scale'])}"
        put(prefix + "Comp", f"{r['comp_mean']:.3f}")
        if r["deg_comp_pct"] is not None:
            put(prefix + "DegComp", f"{r['deg_comp_pct']:.1f}")

    # E8-a/b
    for r in extra["e8"]["rows"]:
        prefix = f"Fid{SC_WORDS[r['scenario']]}{num_word(r['decision_interval'])}"
        put(prefix + "Xmax", _fmt_sci_or_fixed(r["x_max_abs"]))
        put(prefix + "Ymax", _fmt_sci_or_fixed(r["y_max_abs"]))
        put(prefix + "TermAgree", f"{r['term_agreement']:.3f}")
        put(prefix + "CorrProg", f"{r['corr_progress']:.4f}")
        put(prefix + "CorrSafety", f"{r['corr_safety']:.4f}")
        put(prefix + "CorrEff", f"{r['corr_efficiency']:.4f}")
        put(prefix + "Steps", str(int(r["steps_compared"])))

    # E8-c
    e8c = extra["e8c"]
    put("SimRealOkRuns", str(int(e8c["ok"])))
    put("SimRealTotalRuns", str(int(e8c["total"])))
    for g in e8c["groups"]:
        prefix = f"SimReal{SC_WORDS[g['scenario']]}{METHOD_WORDS[g['method']]}"
        put(prefix + "SimComp", f"{g['comp_sim']:.3f}")
        put(prefix + "RealComp", f"{g['comp_real']:.3f}")
        put(prefix + "AbsComp", f"{g['comp_abs']:.3f}")
        if g["comp_ci_lo"] is not None and g["comp_ci_hi"] is not None:
            put(prefix + "AbsCompCiLo", f"{g['comp_ci_lo']:.3f}")
            put(prefix + "AbsCompCiHi", f"{g['comp_ci_hi']:.3f}")
        put(prefix + "SimRet", f"{g['ret_sim']:.2f}")
        put(prefix + "RealRet", f"{g['ret_real']:.2f}")
        put(prefix + "AbsRet", f"{g['ret_abs']:.2f}")
        if g["ret_ci_lo"] is not None and g["ret_ci_hi"] is not None:
            put(prefix + "AbsRetCiLo", f"{g['ret_ci_lo']:.2f}")
            put(prefix + "AbsRetCiHi", f"{g['ret_ci_hi']:.2f}")
        put(prefix + "SimLos", f"{g['los_sim']:.2f}")
        put(prefix + "RealLos", f"{g['los_real']:.2f}")
        put(prefix + "AbsLos", f"{g['los_abs']:.2f}")

    # E12 正式双维消融（真实引擎 + FakeEngine 同预算对照）
    e12 = extra.get("e12") or {}
    for out_key, prefix in (("lam", "FormalLam"), ("interval", "FormalInt")):
        if out_key not in e12:
            continue
        for side, side_word in (("real", "Real"), ("fake", "Fake")):
            for pt in e12[out_key]["sides"][side]:
                w = formal_word(pt["value"])
                put(prefix + side_word + "Comp" + w, f"{pt['comp_mean']:.3f}")
                put(prefix + side_word + "Coll" + w, f"{pt['collision_max']:.3f}")
        put(prefix + "SameDirComp", str(int(e12[out_key]["same_dir_comp"])))
        put(prefix + "TotalComp", str(int(e12[out_key]["total_comp"])))

    # Repro / E2
    rep = extra["repro"]
    put("AdapterFidMaxAbs", _fmt_sci_or_fixed(float(rep["e2_max_abs"])))
    put("DetMaxAbsDiff", f"{float(rep['det_two_run_max_abs_diff']):.1f}")
    put("ReplayMaxXyDiff", _fmt_sci_or_fixed(float(rep["replay_max_xy_diff"])))

    return dict(sorted(out.items()))


def _diff_paths(a: Any, b: Any, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        diffs: list[str] = []
        for k in sorted(set(a) | set(b)):
            sub = f"{path}.{k}" if path else str(k)
            if k not in a or k not in b:
                diffs.append(f"{sub}: 键缺失或不一致")
            else:
                diffs.extend(_diff_paths(a[k], b[k], sub))
        return diffs
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: 列表长度 {len(a)} != {len(b)}"]
        diffs = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            diffs.extend(_diff_paths(x, y, f"{path}[{i}]"))
        return diffs
    if a != b:
        return [f"{path}: 存储值={a!r} 重算值={b!r}"]
    return []


def verify_extra_tables(stored: dict[str, Any], recomputed: dict[str, Any]) -> dict[str, Any]:
    """比对存储的附加表与从原始 JSON 重算结果是否完全一致。"""
    diffs = _diff_paths(stored, recomputed)
    if diffs:
        raise ValueError("附加表字段不一致:\n  - " + "\n  - ".join(diffs[:20]))
    return {"checked": True, "top_level_keys": sorted(stored.keys())}
