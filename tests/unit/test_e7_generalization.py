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
