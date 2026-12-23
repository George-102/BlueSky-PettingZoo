"""一键复现的确定性对比脚本（repro-001）。

对比归档基线 `results/determinism.json` 与本次复现运行的 `check_determinism.py` 输出，
逐项核验确定性指标在显式声明的容差内一致，并把容差、逐项结果与排除项写入复现报告 JSON。

用法：
    uv run python scripts/reproduce.py --run-check   # 先跑一次确定性核验，再与归档基线比对
    uv run python scripts/reproduce.py               # 直接比对已有当前结果
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "results" / "determinism.json"
DEFAULT_CURRENT = ROOT / "results" / "determinism_repro.json"
DEFAULT_REPORT = ROOT / "results" / "repro_report.json"

# 仅纳入引擎状态推进、动作重放与场景指纹等确定性指标；墙钟与运行环境元数据不参与逐位一致性。
DETERMINISTIC_METRICS: tuple[str, ...] = (
    "engine",
    "scenario",
    "n_aircraft",
    "seed",
    "requested_steps",
    "reset_same_env_max_abs_diff",
    "reset_rebuilt_env_max_abs_diff",
    "two_run_max_abs_diff",
    "two_run_actions_identical",
    "two_run_same_steps",
    "two_run_returns_max_abs_diff",
    "run1_steps",
    "replay_max_abs_diff_xy",
    "replay_sim_time_abs_diff",
    "scenario_fingerprint",
    "deterministic",
)

# 引擎状态推进与动作重放容差 0.0（精确逐位一致）；非数值字段要求精确相等。
TOLERANCES: dict[str, float | str] = {
    "engine": "exact",
    "scenario": "exact",
    "n_aircraft": "exact",
    "seed": "exact",
    "requested_steps": "exact",
    "reset_same_env_max_abs_diff": 0.0,
    "reset_rebuilt_env_max_abs_diff": 0.0,
    "two_run_max_abs_diff": 0.0,
    "two_run_actions_identical": "exact",
    "two_run_same_steps": "exact",
    "two_run_returns_max_abs_diff": 0.0,
    "run1_steps": "exact",
    "replay_max_abs_diff_xy": 0.0,
    "replay_sim_time_abs_diff": 0.0,
    "scenario_fingerprint": "exact",
    "deterministic": "exact",
}

EXCLUDED_REASONS: dict[str, str] = {
    "wall_time_s": "墙钟耗时随机器负载与 CPU 频率变化，不参与逐位一致性比较",
    "env": "平台/Python/依赖版本/硬件元数据用于溯源，不作为数值一致性指标",
}
EXCLUDED_METRICS: tuple[str, ...] = tuple(EXCLUDED_REASONS)


def _compare_one(
    metric: str, baseline: dict[str, Any], current: dict[str, Any], tolerance: float | str
) -> dict[str, Any]:
    b = baseline.get(metric)
    c = current.get(metric)
    if b is None or c is None:
        passed = b is None and c is None
        return {"metric": metric, "baseline": b, "current": c, "tolerance": tolerance, "passed": passed}
    if tolerance == "exact":
        passed = b == c
        return {"metric": metric, "baseline": b, "current": c, "tolerance": tolerance, "passed": passed}
    if isinstance(b, bool) or isinstance(c, bool) or not isinstance(b, (int, float)) or not isinstance(c, (int, float)):
        return {"metric": metric, "baseline": b, "current": c, "tolerance": tolerance, "passed": False}
    diff = abs(float(b) - float(c))
    return {
        "metric": metric,
        "baseline": b,
        "current": c,
        "tolerance": tolerance,
        "abs_diff": diff,
        "passed": diff <= float(tolerance),
    }


def compare_determinism(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    report_path: Path | None = None,
    tolerances: dict[str, float | str] | None = None,
) -> dict[str, Any]:
    """逐项比对确定性指标；报告含容差、排除项与每项结果。不抛异常，返回 ok 字段。"""
    tol = dict(TOLERANCES if tolerances is None else tolerances)
    assert set(tol) == set(DETERMINISTIC_METRICS), "容差声明必须覆盖全部确定性指标且无冗余"
    comparisons = [_compare_one(m, baseline, current, tol[m]) for m in DETERMINISTIC_METRICS]
    failed = [c["metric"] for c in comparisons if not c["passed"]]
    report: dict[str, Any] = {
        "ok": not failed,
        "failed": failed,
        "tolerances": tol,
        "excluded_metrics": dict(EXCLUDED_REASONS),
        "comparisons": comparisons,
        "baseline_env": baseline.get("env"),
        "current_env": current.get("env"),
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="复现确定性指标逐项对比（repro-001）")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--current", type=Path, default=DEFAULT_CURRENT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--run-check", action="store_true", help="先执行 check_determinism.py 生成当前结果")
    parser.add_argument("--engine", default="bluesky", choices=("bluesky", "fake"))
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args(argv)

    if args.run_check or not args.current.exists():
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "check_determinism.py"),
            "--engine",
            args.engine,
            "--steps",
            str(args.steps),
            "--out",
            str(args.current),
        ]
        subprocess.check_call(cmd, cwd=ROOT)

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    current = json.loads(args.current.read_text(encoding="utf-8"))
    report = compare_determinism(baseline, current, report_path=args.report)
    if report["ok"]:
        print(f"REPRODUCE_DETERMINISM_OK: {len(report['comparisons'])} 项确定性指标逐项一致，报告 {args.report}")
        return 0
    print(f"REPRODUCE_DETERMINISM_FAILED: {report['failed']}，报告 {args.report}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
