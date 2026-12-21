"""长跑稳健性与资源守护（train-008）。

覆盖：步数/超时守护、worker 异常重试上限、内存随步数采样、run.log 轮转。
TDD：本文件先于实现写入，确认红后再实现。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.experiment import runner
from bluesky_pettingzoo.experiment.guard import (
    ResourceLimitError,
    RunGuard,
    RunLimits,
    process_rss_bytes,
)
from bluesky_pettingzoo.experiment.run_store import ProgressRecord


def _protocol_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": "unit_guard",
        "engine": "fake",
        "formal": False,
        "device": "cpu",
        "workers": 1,
        "out_root": "results",
        "scenarios": [{"name": "crossing", "n_aircraft": 2}],
        "methods": ["ippo"],
        "train_seeds": [0],
        "eval_seeds": [10, 11],
        "train_seed_offset": 1000,
        "train_steps_by_scenario": {"crossing": 96},
        "rollout_steps": 32,
        "trainer": {
            "hidden": [8, 8],
            "epochs": 1,
            "minibatch_size": 8,
            "lr": 0.001,
            "reward_scale": 0.02,
        },
    }
    data.update(overrides)
    return data


def _write(tmp_path: Path, data: dict, name: str = "proto.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


# ------------------------------------------------------------------ 基础工具


def test_process_rss_bytes_non_negative() -> None:
    assert process_rss_bytes() >= 0


def test_process_rss_bytes_positive_on_supported_platforms() -> None:
    """Windows/Linux 下必须拿到真实 RSS，回归 64 位句柄截断导致恒为 0 的 bug。"""
    import sys

    if sys.platform == "win32" or sys.platform.startswith("linux"):
        assert process_rss_bytes() > 0


def test_run_limits_reject_negative_values() -> None:
    with pytest.raises(ValueError, match="max_steps"):
        RunLimits(max_steps=-1)
    with pytest.raises(ValueError, match="max_wall_seconds"):
        RunLimits(max_wall_seconds=-1.0)
    with pytest.raises(ValueError, match="log_backups"):
        RunLimits(log_backups=-1)


# ------------------------------------------------------------------ 守护判定


def test_guard_step_and_wall_limits(tmp_path: Path) -> None:
    guard = RunGuard(RunLimits(max_steps=100, max_wall_seconds=5.0), tmp_path)
    guard.check(done_steps=100, elapsed=4.0)  # 边界内不抛
    with pytest.raises(ResourceLimitError, match="max_steps"):
        guard.check(done_steps=101, elapsed=4.0)
    with pytest.raises(ResourceLimitError, match="max_wall_seconds"):
        guard.check(done_steps=50, elapsed=5.1)


def test_guard_zero_limits_disable_checks(tmp_path: Path) -> None:
    guard = RunGuard(RunLimits(), tmp_path)
    guard.check(done_steps=10**9, elapsed=10**6)  # 0 表示关闭，不抛


# ------------------------------------------------------------------ 日志轮转


def test_log_rotation_keeps_bounded_backups(tmp_path: Path) -> None:
    guard = RunGuard(RunLimits(log_max_bytes=200, log_backups=2), tmp_path)
    for i in range(20):
        guard.log(f"line-{i}-" + "x" * 30)
    assert (tmp_path / "run.log").exists()
    assert (tmp_path / "run.1.log").exists()
    assert (tmp_path / "run.2.log").exists()
    assert not (tmp_path / "run.3.log").exists()
    assert (tmp_path / "run.log").stat().st_size <= 200
    assert "line-19" in (tmp_path / "run.log").read_text(encoding="utf-8")


def test_log_disabled_rotation_writes_single_file(tmp_path: Path) -> None:
    guard = RunGuard(RunLimits(), tmp_path)
    for i in range(20):
        guard.log(f"line-{i}")
    assert (tmp_path / "run.log").exists()
    assert not list(tmp_path.glob("run.*.log"))


# ------------------------------------------------------------------ 内存采样


def test_memory_samples_written_with_done_steps(tmp_path: Path) -> None:
    guard = RunGuard(RunLimits(memory_sample_every=1), tmp_path)
    guard.sample_memory(done_steps=32, elapsed=1.0)
    guard.sample_memory(done_steps=64, elapsed=2.0)
    payload = json.loads((tmp_path / "resource.json").read_text(encoding="utf-8"))
    assert len(payload["samples"]) == 2
    assert payload["samples"][0]["done_steps"] == 32
    assert payload["samples"][1]["done_steps"] == 64
    assert all(s["rss_bytes"] >= 0 for s in payload["samples"])


def test_memory_sample_every_skips_intermediate_rollouts(tmp_path: Path) -> None:
    guard = RunGuard(RunLimits(memory_sample_every=2), tmp_path)
    for step in (32, 64, 96, 128):
        guard.sample_memory(done_steps=step, elapsed=float(step))
    payload = json.loads((tmp_path / "resource.json").read_text(encoding="utf-8"))
    assert [s["done_steps"] for s in payload["samples"]] == [32, 96]


# ------------------------------------------------------------------ 集成：execute_run


def test_execute_run_step_limit_marks_failed_and_keeps_log(tmp_path: Path) -> None:
    proto = load_protocol(_write(tmp_path, _protocol_dict()))
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "limited"
    with pytest.raises(ResourceLimitError, match="max_steps"):
        runner.execute_run(
            proto, spec, run_dir=run_dir, log=None, limits=RunLimits(max_steps=16)
        )
    prog = ProgressRecord.load(run_dir / "progress.json")
    assert prog is not None
    assert prog.status == "failed"
    assert "max_steps" in prog.error
    assert (run_dir / "run.log").exists()
    assert "资源守护" in (run_dir / "run.log").read_text(encoding="utf-8")
    assert not (run_dir / "eval.json").exists()
    guard_data = json.loads((run_dir / "guard.json").read_text(encoding="utf-8"))
    assert guard_data["error"]["reason"] == "max_steps"
    assert guard_data["done_steps"] >= 32


def test_execute_run_wall_limit_marks_failed(tmp_path: Path) -> None:
    proto = load_protocol(_write(tmp_path, _protocol_dict()))
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "timeout"
    with pytest.raises(ResourceLimitError, match="max_wall_seconds"):
        runner.execute_run(
            proto, spec, run_dir=run_dir, log=None,
            limits=RunLimits(max_wall_seconds=0.0001),
        )
    prog = ProgressRecord.load(run_dir / "progress.json")
    assert prog is not None and prog.status == "failed"
    guard_data = json.loads((run_dir / "guard.json").read_text(encoding="utf-8"))
    assert guard_data["error"]["reason"] == "max_wall_seconds"


def test_execute_run_records_memory_trend_over_rollouts(tmp_path: Path) -> None:
    proto = load_protocol(_write(tmp_path, _protocol_dict()))
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "mem"
    runner.execute_run(
        proto, spec, run_dir=run_dir, log=None,
        limits=RunLimits(memory_sample_every=1),
    )
    payload = json.loads((run_dir / "resource.json").read_text(encoding="utf-8"))
    assert [s["done_steps"] for s in payload["samples"]] == [32, 64, 96]
    assert payload["run_key"] == spec.key()


def test_execute_run_rotates_run_log(tmp_path: Path) -> None:
    proto = load_protocol(_write(tmp_path, _protocol_dict()))
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "rot"
    runner.execute_run(
        proto, spec, run_dir=run_dir, log=None,
        limits=RunLimits(log_max_bytes=120, log_backups=2),
    )
    assert (run_dir / "run.log").exists()
    assert (run_dir / "run.1.log").exists()
    assert (run_dir / "progress.json").exists()


# ------------------------------------------------------------------ worker 异常退出与重试上限


def test_single_worker_retry_exhausted_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """worker 持续失败时达到重试上限后抛错，不无限重试（train-008）。"""
    from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
    from bluesky_pettingzoo.marl import trajectory_sampler as ts
    from bluesky_pettingzoo.marl.ippo import IPPOTrainer

    cfg = {
        "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
        "termination": {"los_tolerance": 100.0},
    }
    env = BlueSkyParallelEnv(engine="fake", config=cfg)
    trainer = IPPOTrainer(
        env=env, hidden=[8, 8], epochs=1, minibatch_size=8, lr=0.001,
        seed=0, reward_scale=0.02, device="cpu",
    )
    calls = {"n": 0}

    def always_fail(task: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        raise RuntimeError("worker crashed hard")

    try:
        monkeypatch.setattr(ts, "_collect_chunk", always_fail)
        sampler = ts.TrajectorySampler.from_trainer(trainer, n_workers=1, max_retries=2)
        with pytest.raises(RuntimeError, match="worker crashed hard"):
            sampler.collect(trainer, steps=16, seed=1000)
        assert calls["n"] == 3  # 首次 + 2 次重试，严格上限
    finally:
        env.close()


def test_pool_result_rebuilds_pool_on_worker_crash() -> None:
    """进程池损坏时重建 pool 并重试该分片，重试次数受 max_retries 约束。"""
    from bluesky_pettingzoo.marl import trajectory_sampler as ts

    class BrokenPool(Exception):
        pass

    class FakeResult:
        def __init__(self, fail: bool) -> None:
            self.fail = fail

        def get(self) -> dict[str, Any]:
            if self.fail:
                raise BrokenPool("worker exited")
            return {"steps": 16}

    class FakePool:
        def __init__(self, fail: bool) -> None:
            self.fail = fail
            self.terminated = False

        def apply_async(self, fn: Any, args: Any) -> FakeResult:
            return FakeResult(self.fail)

        def terminate(self) -> None:
            self.terminated = True

        def join(self) -> None:
            pass

    class FakeCtx:
        def __init__(self) -> None:
            self.created = 0

        def Pool(self, processes: int) -> FakePool:  # noqa: N802 - 模拟 mp ctx API
            self.created += 1
            # 重建的池恢复健康，验证"崩溃后重试成功"路径
            return FakePool(fail=self.created < 1)

    ctx = FakeCtx()
    holder: dict[str, Any] = {"pool": FakePool(fail=True)}
    stats: dict[str, Any] = {}
    sampler = ts.TrajectorySampler(
        config={}, engine="fake", n_agents=2, k=3, state_dim=27, hidden=[8, 8],
        method="ippo", trainer_kwargs={}, n_workers=2, max_retries=2,
    )
    out = sampler._pool_result_with_retry(
        FakeResult(fail=True), {}, ctx, holder, stats
    )
    assert out["steps"] == 16
    assert stats["worker_retries"] == 1
    assert ctx.created == 1  # 重建一次进程池
    assert holder["pool"].terminated is False  # 新池仍在使用


# ------------------------------------------------------------------ CLI 参数


def test_cli_flags_wire_resource_limits() -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "experiments" / "run_protocol.py"
    spec = importlib.util.spec_from_file_location("_exp_run_protocol_guard", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.build_parser().parse_args([
        "proto.yaml", "--max-steps", "1000", "--max-wall-seconds", "3600",
        "--memory-sample-every", "2", "--log-max-bytes", "4096", "--log-backups", "5",
    ])
    assert args.max_steps == 1000
    assert args.max_wall_seconds == 3600.0
    assert args.memory_sample_every == 2
    assert args.log_max_bytes == 4096
    assert args.log_backups == 5
