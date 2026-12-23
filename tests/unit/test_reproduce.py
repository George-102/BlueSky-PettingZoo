"""repro-001：一键复现入口与确定性指标逐项比对回归测试。"""
from __future__ import annotations

import importlib.util
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_reproduce():
    spec = importlib.util.spec_from_file_location("_bpz_reproduce_test", ROOT / "scripts" / "reproduce.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_result(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "engine": "bluesky",
        "scenario": "crossing",
        "n_aircraft": 2,
        "seed": 0,
        "requested_steps": 20,
        "reset_same_env_max_abs_diff": 0.0,
        "reset_rebuilt_env_max_abs_diff": 0.0,
        "two_run_max_abs_diff": 0.0,
        "two_run_actions_identical": True,
        "two_run_same_steps": True,
        "two_run_returns_max_abs_diff": 0.0,
        "run1_steps": 20,
        "replay_max_abs_diff_xy": 0.0,
        "replay_sim_time_abs_diff": 0.0,
        "scenario_fingerprint": "60dd248224347abe",
        "deterministic": True,
        "wall_time_s": 11.35,
        "env": {"platform": "Windows-11", "python": "3.12.16"},
    }
    base.update(overrides)
    return base


def test_compare_determinism_passes_and_records_tolerances(tmp_path: Path) -> None:
    rep = _load_reproduce()
    baseline = _sample_result()
    current = _sample_result(wall_time_s=9.87, env={"platform": "Linux", "python": "3.15.3"})
    out = tmp_path / "repro_report.json"
    report = rep.compare_determinism(baseline, current, report_path=out)
    assert report["ok"] is True
    assert report["failed"] == []
    assert set(rep.TOLERANCES) == set(rep.DETERMINISTIC_METRICS)
    assert set(rep.EXCLUDED_METRICS) == {"wall_time_s", "env"}
    assert report["tolerances"] == rep.TOLERANCES
    assert report["excluded_metrics"] == rep.EXCLUDED_REASONS
    assert all(c["passed"] for c in report["comparisons"])
    assert len(report["comparisons"]) == len(rep.DETERMINISTIC_METRICS)
    assert json.loads(out.read_text(encoding="utf-8")) == report


def test_compare_determinism_rejects_numeric_drift_and_fingerprint_change(tmp_path: Path) -> None:
    rep = _load_reproduce()
    out = tmp_path / "repro_report.json"
    report = rep.compare_determinism(
        _sample_result(),
        _sample_result(two_run_max_abs_diff=1e-6, scenario_fingerprint="0000000000000000"),
        report_path=out,
    )
    assert report["ok"] is False
    assert set(report["failed"]) == {"two_run_max_abs_diff", "scenario_fingerprint"}
    assert not json.loads(out.read_text(encoding="utf-8"))["ok"]


def test_repo_baseline_has_all_deterministic_metrics_and_self_compares() -> None:
    rep = _load_reproduce()
    baseline = json.loads((ROOT / "results" / "determinism.json").read_text(encoding="utf-8"))
    assert set(rep.DETERMINISTIC_METRICS).issubset(baseline)
    assert rep.compare_determinism(baseline, baseline, report_path=None)["ok"] is True


def test_mise_reproduce_task_declares_full_pipeline() -> None:
    cfg = tomllib.loads((ROOT / "mise.toml").read_text(encoding="utf-8"))
    task = cfg["tasks"]["reproduce"]
    run = task["run"]
    for token in ("mise run init", "mise run exp:smoke", "mise run stats:verify", "scripts/reproduce.py"):
        assert token in run, f"mise run reproduce 缺少步骤: {token}"
