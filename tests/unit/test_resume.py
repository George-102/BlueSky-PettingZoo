"""checkpoint、断点续训与 run 隔离（train-003）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.experiment import runner
from bluesky_pettingzoo.experiment.run_store import ProgressRecord

RUN_FILES = (
    "config.json",
    "progress.json",
    "checkpoint.pt",
    "train_history.json",
    "eval.json",
    "run.log",
)


def _protocol_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": "unit_resume",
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


TIMING_METRICS = {"env_steps_per_sec"}  # 墙钟吞吐量本质不可逐位复现


def _assert_metrics_close(a: dict, b: dict) -> None:
    assert set(a) == set(b)
    for key in a:
        if key in TIMING_METRICS:
            continue
        assert a[key]["mean"] == pytest.approx(b[key]["mean"], rel=1e-6, abs=1e-9)
        assert a[key]["std"] == pytest.approx(b[key]["std"], rel=1e-6, abs=1e-9)


# ---------------------------------------------------------------- run 目录产物


def test_execute_run_writes_all_run_files(tmp_path: Path) -> None:
    proto = load_protocol(_write(tmp_path, _protocol_dict()))
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "seed0"
    result = runner.execute_run(proto, spec, run_dir=run_dir, log=None)
    for name in RUN_FILES:
        assert (run_dir / name).exists(), name
    assert not list(run_dir.glob("*.tmp"))
    prog = ProgressRecord.load(run_dir / "progress.json")
    assert prog is not None
    assert prog.status == "done"
    assert prog.done_rollouts == 3
    assert prog.done_steps == 96
    assert prog.attempts == 1
    assert prog.protocol_sha256 == proto.sha256()
    assert prog.run_key == spec.key()
    assert prog.wall_time > 0
    hist = json.loads((run_dir / "train_history.json").read_text(encoding="utf-8"))
    assert len(hist) == 3
    eval_saved = json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))
    assert "task_completion_rate" in eval_saved["metrics"]
    assert eval_saved["eval_seeds"] == [10, 11]
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["run_key"] == spec.key()
    assert cfg["protocol_sha256"] == proto.sha256()
    assert cfg["train_steps"] == 96
    assert result["device"] == "cpu"
    assert len(result["training_history"]) == 3


def test_baseline_run_has_marker_checkpoint_and_done_progress(tmp_path: Path) -> None:
    proto = load_protocol(_write(tmp_path, _protocol_dict(methods=["rule"])))
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "rule0"
    result = runner.execute_run(proto, spec, run_dir=run_dir, log=None)
    for name in RUN_FILES:
        assert (run_dir / name).exists(), name
    prog = ProgressRecord.load(run_dir / "progress.json")
    assert prog is not None and prog.status == "done"
    assert prog.done_rollouts == 0 and prog.done_steps == 0
    assert result["training_history"] == []
    assert json.loads((run_dir / "train_history.json").read_text(encoding="utf-8")) == []


# ---------------------------------------------------------------- 中断与续训


def test_interrupt_then_resume_matches_uninterrupted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    proto = load_protocol(_write(tmp_path, _protocol_dict()))
    spec = proto.expand_runs()[0]

    full_dir = tmp_path / "full"
    full = runner.execute_run(proto, spec, run_dir=full_dir, log=None)
    full_hist = json.loads((full_dir / "train_history.json").read_text(encoding="utf-8"))
    assert len(full_hist) == 3

    real_save = runner.save_checkpoint
    state = {"calls": 0}

    def flaky_save(*args: Any, **kwargs: Any) -> None:
        real_save(*args, **kwargs)
        state["calls"] += 1
        if state["calls"] == 1:
            raise KeyboardInterrupt("simulated interruption")

    monkeypatch.setattr(runner, "save_checkpoint", flaky_save)
    part_dir = tmp_path / "part"
    with pytest.raises(KeyboardInterrupt):
        runner.execute_run(proto, spec, run_dir=part_dir, log=None)

    prog = ProgressRecord.load(part_dir / "progress.json")
    assert prog is not None
    assert prog.status == "failed"
    assert prog.done_rollouts == 1
    assert prog.done_steps == 32
    assert prog.attempts == 1
    assert "KeyboardInterrupt" in prog.error
    assert (part_dir / "checkpoint.pt").exists()
    assert not (part_dir / "eval.json").exists()

    monkeypatch.setattr(runner, "save_checkpoint", real_save)
    resumed = runner.execute_run(proto, spec, run_dir=part_dir, resume=True, log=None)

    prog2 = ProgressRecord.load(part_dir / "progress.json")
    assert prog2 is not None
    assert prog2.status == "done"
    assert prog2.done_rollouts == 3
    assert prog2.done_steps == 96
    assert prog2.attempts == 2
    assert prog2.error == ""

    resumed_hist = json.loads((part_dir / "train_history.json").read_text(encoding="utf-8"))
    assert len(resumed_hist) == 3
    for a, b in zip(full_hist, resumed_hist, strict=True):
        assert set(a) == set(b)
        for key in a:
            assert a[key] == pytest.approx(b[key], rel=1e-6, abs=1e-9)
    _assert_metrics_close(resumed["metrics"], full["metrics"])
    log_text = (part_dir / "run.log").read_text(encoding="utf-8")
    assert "checkpoint" in log_text


def test_resume_without_checkpoint_restarts_from_zero(tmp_path: Path) -> None:
    proto = load_protocol(_write(tmp_path, _protocol_dict()))
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "missing_checkpoint"

    real_save = runner.save_checkpoint
    calls = 0

    def interrupt_after_first(*args: Any, **kwargs: Any) -> None:
        nonlocal calls
        real_save(*args, **kwargs)
        calls += 1
        if calls == 1:
            raise KeyboardInterrupt("simulated interruption")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(runner, "save_checkpoint", interrupt_after_first)
        with pytest.raises(KeyboardInterrupt):
            runner.execute_run(proto, spec, run_dir=run_dir, log=None)

    (run_dir / "checkpoint.pt").unlink()
    resumed = runner.execute_run(proto, spec, run_dir=run_dir, resume=True, log=None)

    prog = ProgressRecord.load(run_dir / "progress.json")
    assert prog is not None
    assert prog.status == "done"
    assert prog.done_steps == 96
    assert prog.done_rollouts == 3
    assert prog.attempts == 2
    assert len(resumed["training_history"]) == 3
    log_text = (run_dir / "run.log").read_text(encoding="utf-8")
    assert "start attempt=2 resume=False done_steps=0/96" in log_text
    assert "checkpoint" in log_text


def test_resume_skips_done_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    proto = load_protocol(_write(tmp_path, _protocol_dict(methods=["rule"])))
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "rule_done"
    first = runner.execute_run(proto, spec, run_dir=run_dir, log=None)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("done run 不应再次执行")

    monkeypatch.setattr(runner, "Evaluator", boom)
    monkeypatch.setattr(runner, "run_training", boom)
    again = runner.execute_run(proto, spec, run_dir=run_dir, resume=True, log=None)
    assert again["metrics"] == first["metrics"]
    prog = ProgressRecord.load(run_dir / "progress.json")
    assert prog is not None
    assert prog.attempts == 1
    assert prog.status == "done"
    assert "跳过" in (run_dir / "run.log").read_text(encoding="utf-8")


def test_resume_rejects_protocol_hash_mismatch(tmp_path: Path) -> None:
    p1 = load_protocol(_write(tmp_path, _protocol_dict(methods=["rule"])))
    spec = p1.expand_runs()[0]
    run_dir = tmp_path / "hash_mismatch"
    runner.execute_run(p1, spec, run_dir=run_dir, log=None)

    p2 = load_protocol(_write(tmp_path, _protocol_dict(methods=["rule"], rollout_steps=16)))
    spec2 = p2.expand_runs()[0]
    with pytest.raises(ValueError, match="协议哈希"):
        runner.execute_run(p2, spec2, run_dir=run_dir, resume=True, log=None)


def test_run_protocol_resume_skips_done_run(tmp_path: Path) -> None:
    proto = load_protocol(_write(tmp_path, _protocol_dict(methods=["rule"])))
    out = tmp_path / "r.json"
    meta = tmp_path / "m.json"
    kwargs: dict[str, Any] = {
        "isolated": False,
        "run_root": tmp_path,
        "out_path": out,
        "meta_path": meta,
        "log": None,
    }
    first = runner.run_protocol(proto, **kwargs)
    second = runner.run_protocol(proto, resume=True, **kwargs)
    assert first["runs"][0]["metrics"] == second["runs"][0]["metrics"]
    run_dir = tmp_path / "runs" / "unit_resume" / "crossing" / "rule" / "seed0"
    prog = ProgressRecord.load(run_dir / "progress.json")
    assert prog is not None
    assert prog.attempts == 1
    assert prog.status == "done"


# ---------------------------------------------------------------- 重试、放弃与隔离


def _fake_executor(
    proto: Any, spec: Any, run_dir: Any, *, device: str, resume: bool,
    checkpoint_every: int, protocol_path: str | None,
) -> dict:
    if spec.method == "rule":
        path = Path(run_dir)
        path.mkdir(parents=True, exist_ok=True)
        prev = ProgressRecord.load(path / "progress.json")
        attempts = (prev.attempts if prev is not None else 0) + 1
        ProgressRecord(
            status="failed", attempts=attempts, protocol_sha256=proto.sha256(), run_key=spec.key()
        ).save(path / "progress.json")
        raise RuntimeError("boom")
    return runner.execute_run(
        proto, spec, device=device, run_dir=run_dir, resume=resume,
        checkpoint_every=checkpoint_every, log=None,
    )


def test_failed_run_retried_then_abandoned_without_blocking_others(tmp_path: Path) -> None:
    proto = load_protocol(_write(tmp_path, _protocol_dict(methods=["rule", "random"])))
    out = tmp_path / "r.json"
    meta = tmp_path / "m.json"
    with pytest.raises(RuntimeError, match="rule"):
        runner.run_protocol(
            proto, isolated=True, max_retries=1, run_root=tmp_path,
            out_path=out, meta_path=meta, executor=_fake_executor, log=None,
        )
    base = tmp_path / "runs" / "unit_resume" / "crossing"
    rule_prog = ProgressRecord.load(base / "rule" / "seed0" / "progress.json")
    assert rule_prog is not None
    assert rule_prog.status == "abandoned"
    assert rule_prog.attempts == 2
    assert "boom" in rule_prog.error
    random_prog = ProgressRecord.load(base / "random" / "seed0" / "progress.json")
    assert random_prog is not None
    assert random_prog.status == "done"
    assert not out.exists()


def test_run_not_reaching_done_is_rejected_and_abandoned(tmp_path: Path) -> None:
    proto = load_protocol(_write(tmp_path, _protocol_dict(methods=["rule"])))

    def noop_executor(
        protocol: Any, spec: Any, run_dir: Any, *, device: str, resume: bool,
        checkpoint_every: int, protocol_path: str | None,
    ) -> dict:
        return {"noop": True}

    with pytest.raises(RuntimeError, match="done"):
        runner.run_protocol(
            proto, max_retries=0, run_root=tmp_path,
            out_path=tmp_path / "r.json", meta_path=tmp_path / "m.json",
            executor=noop_executor, log=None,
        )
    prog = ProgressRecord.load(
        tmp_path / "runs" / "unit_resume" / "crossing" / "rule" / "seed0" / "progress.json"
    )
    assert prog is not None
    assert prog.status == "abandoned"


def test_cli_flags_wire_resume_retries_checkpoint_and_isolation(tmp_path: Path) -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "experiments" / "run_protocol.py"
    spec = importlib.util.spec_from_file_location("_exp_run_protocol", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parser = module.build_parser()
    args = parser.parse_args(["proto.yaml"])
    assert args.resume is False and args.max_retries == 0 and args.checkpoint_every == 1
    assert args.in_process is False
    args = parser.parse_args(
        ["proto.yaml", "--resume", "--max-retries", "2", "--checkpoint-every", "4", "--in-process"]
    )
    assert args.resume is True and args.max_retries == 2 and args.checkpoint_every == 4
    assert args.in_process is True


# ---------------------------------------------------------------- 子进程隔离


def test_isolated_subprocess_run_completes(tmp_path: Path) -> None:
    proto_path = _write(tmp_path, _protocol_dict(methods=["rule"]))
    proto = load_protocol(proto_path)
    out = tmp_path / "out.json"
    payload = runner.run_protocol(
        proto, isolated=True, run_root=tmp_path,
        out_path=out, meta_path=tmp_path / "meta.json", log=None,
    )
    assert len(payload["runs"]) == 1
    assert payload["runs"][0]["method"] == "rule"
    run_dir = tmp_path / "runs" / "unit_resume" / "crossing" / "rule" / "seed0"
    for name in RUN_FILES:
        assert (run_dir / name).exists(), name
    prog = ProgressRecord.load(run_dir / "progress.json")
    assert prog is not None and prog.status == "done"
    assert out.exists()


def test_done_run_with_missing_checkpoint_retrains(tmp_path: Path) -> None:
    """跨机器迁移丢失 *.pt 后，--resume 不能把无 checkpoint 的 done run 当成可恢复现场跳过。"""
    proto = load_protocol(_write(tmp_path, _protocol_dict()))
    spec = proto.expand_runs()[0]
    run_dir = tmp_path / "seed0"
    first = runner.execute_run(proto, spec, run_dir=run_dir, log=None)
    assert (run_dir / "checkpoint.pt").exists()
    (run_dir / "checkpoint.pt").unlink()

    second = runner.execute_run(proto, spec, run_dir=run_dir, resume=True, log=None)
    assert (run_dir / "checkpoint.pt").exists(), "done 但 checkpoint 缺失时必须重训补齐"
    assert ProgressRecord.load(run_dir / "progress.json").status == "done"  # type: ignore[union-attr]
    _assert_metrics_close(first["metrics"], second["metrics"])
