"""paper-002：论文附加结果表（E3/E7/E8/FakeE4/显著性）宏生成与一致性校验测试。

TDD：先写失败测试确认红，再实现转绿。所有测试使用独立小型合成夹具，不依赖大结果文件。
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def pe():
    return _load("_paper_extra_test", "experiments/paper_extra.py")


@pytest.fixture
def lm():
    return _load("_latex_macros_p2", "experiments/latex_macros.py")


@pytest.fixture
def cpn():
    return _load("_cpn_p2", "experiments/check_paper_numbers.py")


def _e7_row(sc: str, method: str, dim: str, *, n: int = 4, dt: float = 5.0, js: float = 1.0,
            comp: float = 0.5, deg: float | None = 10.0) -> dict:
    return {
        "scenario": sc,
        "method": method,
        "dimension": dim,
        "n_aircraft": n,
        "decision_interval": dt,
        "jitter_scale": js,
        "level": f"n={n}" if dim == "density" else f"dt={dt}",
        "train_seed": 0,
        "state_dim_mismatch": method == "mappo" and dim == "density" and n != 4,
        "metrics": {
            "task_completion_rate": {"mean": comp},
            "los_count": {"mean": 1.25},
        },
        "degradation_pct": {"task_completion_rate": deg},
    }


def write_fake_results(results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "tables").mkdir(parents=True, exist_ok=True)

    (results_dir / "e3_perf_real.json").write_text(json.dumps({
        "engine": "bluesky", "steps": 20,
        "cases": [
            {"n_aircraft": n, "env_steps_per_sec": 6.0 - i * 0.4, "sim_steps_per_sec": 300.0 - i * 20,
             "latency_ms_p50": 170.0 + i * 10, "latency_ms_p95": 200.0 + i * 25}
            for i, n in enumerate([1, 5, 10, 20, 50])
        ],
    }), encoding="utf-8")
    (results_dir / "e3_perf.json").write_text(json.dumps({
        "engine": "bluesky", "steps": 15,
        "cases": [
            {"n_aircraft": n, "env_steps_per_sec": 3.0 + (0.49 if n == 1 else 0.1)}
            for n in [1, 5, 10, 20, 50, 100]
        ],
    }), encoding="utf-8")

    e4_runs = []
    for si, sc in enumerate(("crossing", "merging", "dense")):
        for mi, me in enumerate(("ippo", "mappo", "rule", "random")):
            base = 0.1 + 0.05 * mi + 0.01 * si
            for seed in range(5):
                e4_runs.append({
                    "scenario": sc, "method": me, "seed": seed,
                    "metrics": {"task_completion_rate": {"mean": base + 0.01 * seed},
                                "episode_return": {"mean": 10.0 * mi + seed}},
                })
    (results_dir / "e4_marl.json").write_text(json.dumps({"runs": e4_runs}), encoding="utf-8")

    sig_rows = []
    for sc in ("crossing", "merging", "dense"):
        for a, b in (("ippo", "mappo"), ("ippo", "random"), ("ippo", "rule"),
                     ("mappo", "random"), ("mappo", "rule"), ("random", "rule")):
            for metric in ("task_completion_rate", "episode_return", "collision_count", "los_count", "conflict_rate", "avg_flight_time", "min_separation_h"):
                sig_rows.append({
                    "scenario": sc, "metric": metric, "a": a, "b": b, "n_pairs": 3,
                    "mean_diff": 0.125, "direction_adjusted_mean_diff": 0.125,
                    "ci_low": 0.05, "ci_high": 0.2, "p_raw": 0.25, "p_holm": 1.0,
                    "cliffs_delta": 0.6667, "significant": False, "favors": "a",
                })
    (results_dir / "tables" / "significance_table.json").write_text(
        json.dumps({"rows": sig_rows}), encoding="utf-8"
    )

    dens_main, dens_mappo, interval, unseen = [], [], [], []
    for si, sc in enumerate(("crossing", "merging", "dense")):
        for n in (2, 4, 6, 8, 12):
            comp = 0.2 + 0.1 * (12 - n) / 10 + 0.01 * si
            dens_main.append(_e7_row(sc, "ippo", "density", n=n, comp=comp, deg=12.5))
            dens_main.append(_e7_row(sc, "rule", "density", n=n, comp=comp + 0.05, deg=3.5))
            dens_main.append(_e7_row(sc, "random", "density", n=n, comp=0.1, deg=None))
            dens_mappo.append(_e7_row(sc, "mappo", "density", n=n, comp=comp * 0.6, deg=20.0))
        for dt in (1.0, 5.0, 10.0):
            for me in ("ippo", "mappo", "rule", "random"):
                interval.append(_e7_row(sc, me, "decision_interval", dt=dt, comp=0.6 if dt == 5.0 else 0.5, deg=5.0))
        for me in ("ippo", "mappo", "rule", "random"):
            unseen.append(_e7_row(sc, me, "unseen_seeds", comp=0.72, deg=-5.88))
    geo_rows = []
    for sc in ("crossing", "merging", "dense"):
        for me in ("ippo", "mappo", "rule", "random"):
            for js in (2.0, 3.0):
                geo_rows.append(_e7_row(sc, me, "geometry", js=js, comp=0.91 if js == 2.0 else 0.83, deg=-3.2))
    (results_dir / "e7_generalization.json").write_text(json.dumps({
        "protocol_sha256": "a" * 64, "train_seeds": [0], "eval_seeds": list(range(10)),
        "rows": geo_rows,
        "tables": {
            "density_main_table": dens_main,
            "density_mappo_table": dens_mappo,
            "interval_table": interval,
            "unseen_seed_table": unseen,
        },
    }), encoding="utf-8")

    scenarios = {}
    for sc in ("crossing", "merging", "parallel"):
        scenarios[sc] = {"intervals": {}}
        for iv in ("1.0", "5.0", "10.0"):
            xmax = 17.46 if sc == "merging" else (15.94 if sc == "parallel" else 2.366e-8)
            scenarios[sc]["intervals"][iv] = {
                "steps_compared": 12 if iv == "5.0" else 24,
                "error": {
                    "x": {"max_abs": xmax, "rmse": xmax / 2},
                    "y": {"max_abs": 0.0, "rmse": 0.0},
                    "alt": {"max_abs": 0.0, "rmse": 0.0},
                    "gs": {"max_abs": 0.0, "rmse": 0.0},
                    "hdg": {"max_abs": 0.0, "rmse": 0.0},
                },
                "reward_term_correlation": {"progress": 1.0, "safety": -0.5, "efficiency": 0.25},
                "termination_agreement": 1.0,
            }
    (results_dir / "e8_fidelity.json").write_text(json.dumps({"scenarios": scenarios}), encoding="utf-8")

    groups = {}
    for sc in ("crossing", "merging", "dense"):
        for me in ("ippo", "mappo"):
            groups[f"{sc}/{me}"] = {
                "task_completion_rate": {
                    "sim_trained_mean": 0.95, "real_trained_mean": 0.84,
                    "abs_gap_mean": 0.11, "abs_gap_ci": {"low": -0.02, "high": 0.32},
                },
                "episode_return": {
                    "sim_trained_mean": 160.0, "real_trained_mean": 100.0,
                    "abs_gap_mean": 60.0, "abs_gap_ci": {"low": 10.0, "high": 120.0},
                },
                "los_count": {
                    "sim_trained_mean": 2.1, "real_trained_mean": 1.9, "abs_gap_mean": 0.2,
                },
            }
    (results_dir / "e8c_sim2real.json").write_text(json.dumps({
        "ok": 18, "total": 18, "groups": groups,
        "real_protocol_sha256": "b" * 64, "fake_protocol_sha256": "c" * 64,
    }), encoding="utf-8")

    (results_dir / "e5_ablation.json").write_text(json.dumps({
        "dimensions": {
            "neighbor_k": [{"k": k, "metrics": {"task_completion_rate": {"mean": 0.75, "std": 0.2}, "episode_return": {"mean": -47.5, "std": 10.0}}} for k in (1, 3, 5, 10)],
            "decision_interval": [{"decision_interval": dt, "metrics": {"task_completion_rate": {"mean": 0.75, "std": 0.2}, "episode_return": {"mean": -47.5, "std": 10.0}}} for dt in (1.0, 5.0, 10.0)],
            "reward_lambda": [{"lambda": lam, "metrics": {"task_completion_rate": {"mean": m, "std": 0.1}, "episode_return": {"mean": -50.0, "std": 5.0}}} for lam, m in ((0.0, 0.0), (0.5, 0.3333), (1.0, 0.1667))],
            "traffic_density": [{"n_aircraft": n, "metrics": {"task_completion_rate": {"mean": 0.75, "std": 0.2}, "episode_return": {"mean": -47.5, "std": 10.0}}} for n in (2, 4, 6)],
        }
    }), encoding="utf-8")

    (results_dir / "e2_fidelity.json").write_text(json.dumps({
        "intervals": {"1.0": {"error": {"x": {"max_abs": 0.0}, "y": {"max_abs": 0.0}}}}
    }), encoding="utf-8")
    (results_dir / "determinism.json").write_text(json.dumps({
        "scenario_fingerprint": "60dd248224347abe", "two_run_max_abs_diff": 0.0,
        "deterministic": True,
    }), encoding="utf-8")
    (results_dir / "tier_b_replay.json").write_text(json.dumps({
        "all_deterministic": True,
        "runs": [{"replay_max_abs_diff_xy": 0.0, "replay_return_abs_diff": 2.27e-13}],
    }), encoding="utf-8")


def test_build_extra_tables_and_macro_names_pure_letters(pe, tmp_path: Path) -> None:
    rdir = tmp_path / "results"
    write_fake_results(rdir)
    extra = pe.build_extra_tables(rdir)
    vals = pe.expected_extra_macro_values(extra)

    import re
    assert vals, "应生成非空宏集合"
    for name in vals:
        assert re.fullmatch(r"Bpz[A-Za-z]+", name), f"宏名必须全字母（LaTeX 宏名不含数字）: {name}"

    # E3 recheck：N=1 env_steps_per_sec=6.0
    assert vals["BpzPerfRealNOneEnvSps"] == "6.00"
    assert vals["BpzAbLamHalfComp"] == "0.333"
    assert vals["BpzPerfRealEnvSpsMin"] == "4.40"
    # v0.1.0 FakeEngine：crossing ippo 五种子 comp 均值 = mean(0.1,0.11,0.12,0.13,0.14)=0.12
    assert vals["BpzFakeCrossingIppoCompMean"] == "0.120"
    # E7 密度 n=12 crossing ippo comp = 0.2 + 0.1*0 + 0 = 0.2（注意公式 12-n=0 -> 0.2）
    assert vals["BpzGenDensCrossingIppoNTwelveComp"] == "0.200"
    assert vals["BpzGenDensCrossingIppoNTwelveDegComp"] == "12.5"
    assert vals["BpzGenUnseenCrossingIppoComp"] == "0.720"
    assert vals["BpzGenGeoCrossingIppoJThreeComp"] == "0.830"
    # E8 merging 5s x max_abs
    assert vals["BpzFidMergingFiveXmax"] == "17.46"
    # E8-c merging/ippo abs comp CI
    assert vals["BpzSimRealMergingIppoAbsComp"] == "0.110"
    assert vals["BpzSimRealMergingIppoAbsCompCiLo"] == "-0.020"
    # 显著性关键比较（固定 p_raw=0.25, p_holm=1.00, 非显著计数=0）
    assert vals["BpzSigTotalCount"] == "126"
    assert vals["BpzSigSignificantCount"] == "0"
    assert vals["BpzSigMinPraw"] == "0.25"
    # 宏值中不应残留未格式化 float 的 NaN
    assert all("nan" not in v.lower() for v in vals.values())


def test_macro_collision_with_base_rejected(lm) -> None:
    table = {"rows": [{"scenario": "crossing", "method": "ippo", "metric": "task_completion_rate",
                       "mean": 0.84, "std": 0.1, "n": 3}]}
    with pytest.raises(ValueError, match="重复宏名"):
        lm.combine_macro_values(table, {"BpzCrossingIppoCompMean": "0.999"})
    combined = lm.combine_macro_values(table, {"BpzGenCustomVal": "1.5"})
    tex = lm.render_macros_from_values(combined)
    assert r"\newcommand{\BpzGenCustomVal}{1.5}" in tex
    assert r"\newcommand{\BpzCrossingIppoCompMean}{0.840}" in tex


def test_verify_extra_tables_detects_tamper(pe, tmp_path: Path) -> None:
    rdir = tmp_path / "results"
    write_fake_results(rdir)
    extra = pe.build_extra_tables(rdir)
    pe.verify_extra_tables(extra, copy.deepcopy(extra))  # 一致应通过

    tampered = copy.deepcopy(extra)
    tampered["e3"]["recheck_cases"][0]["env_steps_per_sec"] = 99.99
    with pytest.raises(ValueError, match="recheck_cases"):
        pe.verify_extra_tables(tampered, extra)


def test_cpn_run_checks_extra_and_legacy_guards(pe, lm, cpn, tmp_path: Path) -> None:
    rdir = tmp_path / "results"
    write_fake_results(rdir)
    # 写一个最小可通过 strict 一致性校验的 E4 结果过于繁琐；此处直接跳过 table bootstrap 重算，
    # 但保留 extra 表 vs 原始 JSON 重算、宏定义比对、numbers.tex 同步与正文检查。
    table = {"rows": [{"scenario": "crossing", "method": "ippo", "metric": "task_completion_rate",
                       "mean": 0.8417, "std": 0.05, "ci_low": 0.8, "ci_high": 0.9, "n": 3}]}
    extra = pe.build_extra_tables(rdir)
    tdir = rdir / "tables"
    (tdir / "stats_table.json").write_text(json.dumps(table), encoding="utf-8")
    extra_path = tdir / "paper_extra_tables.json"
    extra_path.write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")

    combined = lm.combine_macro_values(table, pe.expected_extra_macro_values(extra))
    macros_tex = lm.render_macros_from_values(combined)
    macros_path = tdir / "e4_real_macros.tex"
    macros_path.write_text(macros_tex, encoding="utf-8")
    paper_dir = tmp_path / "paper" / "cas-dc"
    paper_dir.mkdir(parents=True)
    (paper_dir / "numbers.tex").write_text(macros_tex, encoding="utf-8")
    tex_path = paper_dir / "main.tex"
    tex_path.write_text(
        "完成率 \\BpzCrossingIppoCompMean{}，N=1 吞吐 \\BpzPerfRealNOneEnvSps{}。\n", encoding="utf-8"
    )

    rep = cpn.run_checks(
        result_path=rdir / "e4_real.json",
        table_path=tdir / "stats_table.json",
        macros_path=macros_path,
        tex_paths=[tex_path],
        min_macros=2,
        skip_table_consistency=True,
        extra_tables_path=extra_path,
        results_dir=rdir,
    )
    assert rep["ok"] is True and rep["extra_table_consistency"]["checked"] is True

    # 1) 篡改 extra 表文件中的某个数值 -> 与原始结果 JSON 重算不符
    bad_extra = copy.deepcopy(extra)
    bad_extra["e3"]["recheck_cases"][0]["env_steps_per_sec"] = 123.45
    extra_path.write_text(json.dumps(bad_extra), encoding="utf-8")
    with pytest.raises(ValueError, match="附加结果表与原始结果重算不一致"):
        cpn.run_checks(
            result_path=rdir / "e4_real.json", table_path=tdir / "stats_table.json",
            macros_path=macros_path, tex_paths=[tex_path], min_macros=2,
            skip_table_consistency=True, extra_tables_path=extra_path, results_dir=rdir,
        )
    extra_path.write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2) 篡改宏定义中的附加宏数值 -> 与期望宏不符
    tampered_macros = macros_tex.replace(
        r"\newcommand{\BpzPerfRealNOneEnvSps}{6.00}",
        r"\newcommand{\BpzPerfRealNOneEnvSps}{9.99}",
    )
    assert tampered_macros != macros_tex
    macros_path.write_text(tampered_macros, encoding="utf-8")
    with pytest.raises(ValueError, match="BpzPerfRealNOneEnvSps"):
        cpn.run_checks(
            result_path=rdir / "e4_real.json", table_path=tdir / "stats_table.json",
            macros_path=macros_path, tex_paths=[tex_path], min_macros=2,
            skip_table_consistency=True, extra_tables_path=extra_path, results_dir=rdir,
        )
    macros_path.write_text(macros_tex, encoding="utf-8")

    # 3) 旧稿残留口径进入正文 -> 拒绝通过
    tex_path.write_text(
        "旧结论：5 训练种子 × 20 评估种子，完成率 0.99 / 0.89 / 0.93，且使用 $\\times$。\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="旧稿禁用表述"):
        cpn.run_checks(
            result_path=rdir / "e4_real.json", table_path=tdir / "stats_table.json",
            macros_path=macros_path, tex_paths=[tex_path], min_macros=0,
            skip_table_consistency=True, extra_tables_path=extra_path, results_dir=rdir,
        )


def test_e12_formal_ablation_macro_generation_and_tamper(pe, tmp_path: Path) -> None:
    """exp-012 正式双维消融结果进入 paper_extra 与纯字母宏，可被重算门禁拦截篡改。"""
    write_fake_results(tmp_path)

    def _pt(comp: float) -> dict:
        return {
            f"{sc}/{method}": {
                "metrics": {
                    "task_completion_rate": {"mean": comp},
                    "collision_count": {"mean": 0.0},
                }
            }
            for sc in ("crossing", "merging", "dense")
            for method in ("ippo", "mappo")
        }

    e12 = {
        "status": "ok",
        "dimensions": {
            "reward_lambda": {
                "values": [0.0, 0.5, 1.0], "reference_value": 0.0,
                "points": {
                    "real": {"0": _pt(0.8), "0.5": _pt(0.5), "1": _pt(0.2)},
                    "fake": {"0": _pt(0.9), "0.5": _pt(0.6), "1": _pt(0.3)},
                },
                "comparisons": {},
            },
            "decision_interval": {
                "values": [1.0, 5.0, 10.0], "reference_value": 5.0,
                "points": {
                    "real": {"1": _pt(0.2), "5": _pt(0.8), "10": _pt(0.7)},
                    "fake": {"1": _pt(0.25), "5": _pt(0.9), "10": _pt(0.75)},
                },
                "comparisons": {},
            },
        },
    }
    (tmp_path / "e12_ablation.json").write_text(json.dumps(e12), encoding="utf-8")
    extra = pe.build_extra_tables(tmp_path)
    assert "e12" in extra
    macros = pe.expected_extra_macro_values(extra)
    assert macros["BpzFormalLamRealCompZero"] == "0.800"
    assert macros["BpzFormalLamRealCompHalf"] == "0.500"
    assert macros["BpzFormalLamRealCompOne"] == "0.200"
    assert macros["BpzFormalIntRealCompOne"] == "0.200"
    assert macros["BpzFormalIntRealCompFive"] == "0.800"
    assert macros["BpzFormalIntRealCompTen"] == "0.700"
    assert all(k.startswith("Bpz") and k[3:].isalpha() and k[3:].isascii() for k in macros)

    bad = copy.deepcopy(extra)
    bad["e12"]["lam"]["sides"]["real"][0]["comp_mean"] = 0.999
    with pytest.raises(ValueError, match="e12.lam.sides.real"):
        pe.verify_extra_tables(bad, extra)
