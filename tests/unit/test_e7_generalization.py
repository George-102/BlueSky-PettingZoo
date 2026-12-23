"""E7 泛化实验（exp-007）纯函数测试。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_module() -> object:
    path = ROOT / "experiments" / "e7_generalization.py"
    spec = importlib.util.spec_from_file_location("_exp_e7_generalization", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_degradation_pct_sign_and_none() -> None:
    m = _load_module()
    assert m.degradation_pct(5.0, 10.0) == -50.0  # type: ignore[attr-defined]
    assert m.degradation_pct(15.0, 10.0) == 50.0  # type: ignore[attr-defined]
    assert m.degradation_pct(1.0, 0.0) is None  # type: ignore[attr-defined]


def test_variant_config_overrides_are_isolated() -> None:
    m = _load_module()
    base = {
        "scenario": {"name": "crossing", "n_aircraft": 4, "seed": 0, "difficulty": "easy"},
        "simulation": {"dt_sim": 0.1, "decision_interval": 5.0},
    }
    cfg = m.variant_config(  # type: ignore[attr-defined]
        base, n_aircraft=8, decision_interval=1.0, difficulty="hard"
    )
    assert cfg["scenario"]["n_aircraft"] == 8
    assert cfg["scenario"]["difficulty"] == "hard"
    assert cfg["simulation"]["decision_interval"] == 1.0
    # 原配置不被修改
    assert base["scenario"]["n_aircraft"] == 4
    assert base["simulation"]["decision_interval"] == 5.0


def test_build_variants_skips_training_levels() -> None:
    m = _load_module()
    base = {
        "scenario": {"name": "crossing", "n_aircraft": 4, "seed": 0, "difficulty": "easy"},
        "simulation": {"dt_sim": 0.1, "decision_interval": 5.0},
    }
    variants = m.build_variants(  # type: ignore[attr-defined]
        base,
        train_n=4,
        densities=[2, 4, 6],
        intervals=[5.0, 1.0],
        difficulties=["easy", "hard"],
    )
    dims = [(v["dimension"], v["level"]) for v in variants]
    assert ("reference", "train_config") in dims
    assert ("density", "n=4") not in dims
    assert ("density", "n=2") in dims
    assert ("decision_interval", "dt=5.0") not in dims
    assert ("decision_interval", "dt=1.0") in dims
    assert ("geometry", "difficulty=easy") not in dims
    assert ("geometry", "difficulty=hard") in dims


def _synthetic_combo(scenario: str, method: str, ref_return: float = 100.0, var_return: float = 80.0) -> dict:
    base_metrics = {
        "task_completion_rate": {"mean": 0.8, "values": [0.8]},
        "episode_return": {"mean": ref_return, "values": [ref_return]},
        "collision_count": {"mean": 0.1, "values": [0.1]},
    }
    var_metrics = {
        "task_completion_rate": {"mean": 0.4, "values": [0.4]},
        "episode_return": {"mean": var_return, "values": [var_return]},
        "collision_count": {"mean": 0.3, "values": [0.3]},
    }
    variants = [
        {"dimension": "reference", "level": "train_config", "n_aircraft": 4, "decision_interval": 5.0,
         "difficulty": "easy", "jitter_scale": 1.0, "metrics": base_metrics},
        *[
            {"dimension": "density", "level": f"n={n}", "n_aircraft": n, "decision_interval": 5.0,
             "difficulty": "easy", "jitter_scale": 1.0, "metrics": var_metrics}
            for n in (2, 6, 8, 12)
        ],
        *[
            {"dimension": "decision_interval", "level": f"dt={dt}", "n_aircraft": 4, "decision_interval": dt,
             "difficulty": "easy", "jitter_scale": 1.0, "metrics": var_metrics}
            for dt in (1.0, 10.0)
        ],
    ]
    combo = {
        "scenario": scenario, "method": method, "seed": 0, "status": "ok",
        "train_n_aircraft": 4, "train_decision_interval": 5.0, "train_difficulty": "easy",
        "variants": variants,
    }
    return m_decorate(combo)


def m_decorate(combo: dict) -> dict:
    m = _load_module()
    return m.decorate_combo(combo)  # type: ignore[attr-defined]


def test_e7_parser_defaults_match_plan_grid() -> None:
    m = _load_module()
    args = m.build_parser().parse_args(["--protocol", "p.yaml"])  # type: ignore[attr-defined]
    assert {int(x) for x in args.densities.split(",")} == {2, 4, 6, 8, 12}
    assert {float(x) for x in args.intervals.split(",")} == {1.0, 5.0, 10.0}
    assert [int(x) for x in args.unseen_seeds.split(",")] == list(range(10, 20))
    assert args.jitter_scales == "2.0,3.0"


def test_variant_config_supports_jitter_scale() -> None:
    m = _load_module()
    base = {"scenario": {"name": "dense", "n_aircraft": 10}, "simulation": {"dt_sim": 0.1, "decision_interval": 5.0}}
    cfg = m.variant_config(base, jitter_scale=3.0)  # type: ignore[attr-defined]
    assert cfg["scenario"]["jitter_scale"] == 3.0
    assert "jitter_scale" not in base["scenario"]


def test_decorate_combo_direction_aware_and_mappo_mismatch() -> None:
    ip = _synthetic_combo("crossing", "ippo")
    mp = _synthetic_combo("crossing", "mappo")
    for item in ip["variants"]:
        assert item["state_dim_mismatch"] is False
    density_item = next(v for v in mp["variants"] if v["dimension"] == "density")
    assert density_item["state_dim_mismatch"] is True
    assert density_item["handling"]
    ref = ip["variants"][0]
    v = ip["variants"][1]
    # completion 0.8 -> 0.4 为退化 50%（正=变差）；collision 0.1 -> 0.3 为退化 200%
    assert abs(v["degradation_pct"]["task_completion_rate"] - 50.0) < 1e-9
    assert abs(v["degradation_pct"]["collision_count"] - 200.0) < 1e-9
    assert ref["degradation_pct"]["task_completion_rate"] == 0.0


def test_unseen_row_degradation_uses_main_reference() -> None:
    m = _load_module()
    ip = _synthetic_combo("crossing", "ippo")
    ref_metrics = ip["variants"][0]["metrics"]
    unseen = _synthetic_combo("crossing", "ippo", ref_return=50.0)
    row = m.make_unseen_row(  # type: ignore[attr-defined]
        unseen, ref_metrics, eval_seeds=list(range(10)), unseen_seeds=list(range(10, 20))
    )
    assert row["dimension"] == "unseen_seeds"
    assert row["eval_seeds"] == list(range(10, 20))
    assert abs(row["degradation_pct"]["episode_return"] - 50.0) < 1e-9


def test_build_summary_tables_and_writer(tmp_path: Path) -> None:
    import json

    m = _load_module()
    rows = []
    for method in ("ippo", "mappo", "rule", "random"):
        combo = _synthetic_combo("crossing", method)
        rows.extend(m.rows_from_combo(combo, list(range(10))))  # type: ignore[attr-defined]
    tables = m.build_summary_tables(  # type: ignore[attr-defined]
        rows, densities=[2, 4, 6, 8, 12], intervals=[1.0, 5.0, 10.0]
    )
    main = tables["density_main_table"]
    assert {r["method"] for r in main} <= {"ippo", "rule", "random"}
    for method in ("ippo", "rule", "random"):
        ns = {r["n_aircraft"] for r in main if r["method"] == method}
        assert ns == {2, 4, 6, 8, 12}
    mappo_t = tables["density_mappo_table"]
    assert {r["method"] for r in mappo_t} == {"mappo"}
    assert all("handling" in r and "state_dim_mismatch" in r for r in mappo_t)
    assert {r["decision_interval"] for r in tables["interval_table"]} == {1.0, 5.0, 10.0}
    assert all(r["comparability_note"] for r in tables["interval_table"])

    written = m.write_e7_tables(  # type: ignore[attr-defined]
        {"tables": tables, "protocol_sha256": "abc"}, tmp_path
    )
    csv_path = Path(written["csv"])
    json_path = Path(written["json"])
    assert csv_path.exists() and json_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["density_main_table"] == tables["density_main_table"]
