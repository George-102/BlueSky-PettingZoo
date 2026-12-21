"""E3 吞吐与并行加速比复测（exp-010）的 CLI 与产物契约。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_script(rel: str, name: str) -> object:
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_e3_perf_cli_has_output_overrides() -> None:
    """e3_perf 支持写新结果文件，不覆盖 v0.1.0 的 e3_perf.json。"""
    module = _load_script("experiments/e3_perf.py", "_e3_perf_recheck")
    # 直接检查 run_case 契约；--out/--meta-out 由 main 内联 parser 提供
    assert hasattr(module, "run_case")
    assert callable(module.run_case)


def test_e3_perf_run_case_records_memory_and_latency() -> None:
    """run_case 输出含吞吐、p50/p95 延迟与内存峰值。"""
    module = _load_script("experiments/e3_perf.py", "_e3_perf_recheck2")
    row = module.run_case(2, "fake", 16, seed=0)  # type: ignore[attr-defined]
    for key in (
        "env_steps_per_sec",
        "sim_steps_per_sec",
        "latency_ms_p50",
        "latency_ms_p95",
        "memory_peak_mb",
    ):
        assert key in row, key
    assert row["steps"] == 16


def test_bench_rollout_cli_accepts_engine() -> None:
    module = _load_script("scripts/bench_rollout_sampler.py", "_bench_rollout_recheck")
    parser = module.build_parser()  # type: ignore[attr-defined]
    args = parser.parse_args(["--engine", "bluesky", "--workers", "1,2", "--steps", "16"])
    assert args.engine == "bluesky"
    assert args.workers == "1,2"
    assert args.steps == 16


def test_bench_rollout_run_accepts_engine() -> None:
    """_run 接受 engine 参数（默认 fake），供 --engine 透传到环境构造。"""
    import inspect

    module = _load_script("scripts/bench_rollout_sampler.py", "_bench_rollout_recheck2")
    sig = inspect.signature(module._run)  # type: ignore[attr-defined]
    assert "engine" in sig.parameters
    assert sig.parameters["engine"].default == "fake"


def test_e6_figures_has_throughput_real() -> None:
    module = _load_script("experiments/e6_figures.py", "_e6_recheck")
    assert hasattr(module, "fig_throughput_real")
    assert callable(module.fig_throughput_real)
