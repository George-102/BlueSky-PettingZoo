"""run 级分片调度与并发控制（train-005）。"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path
from threading import Lock
from typing import Any

import pytest
import yaml

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.experiment import runner
from bluesky_pettingzoo.experiment.run_store import (
    STATUS_DONE,
    ProgressRecord,
    atomic_write_json,
)


def test_shard_runs_partition_without_overlap() -> None:
    runs = [f"r{i}" for i in range(5)]
    first = runner.shard_runs(runs, 0, 2)
    second = runner.shard_runs(runs, 1, 2)
    assert first == ["r0", "r2", "r4"]
    assert second == ["r1", "r3"]
    assert set(first) | set(second) == set(runs)
    assert not set(first) & set(second)


def test_shard_runs_rejects_invalid_shard() -> None:
    with pytest.raises(ValueError, match="shard_count"):
        runner.shard_runs(["a"], 0, 0)
    with pytest.raises(ValueError, match="shard_index"):
        runner.shard_runs(["a"], 2, 2)


def test_validate_workers_rejects_above_cpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    assert runner.validate_workers(2) == 2
    with pytest.raises(ValueError, match="CPU"):
        runner.validate_workers(3)


def _protocol_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": "unit_shard",
        "engine": "fake",
        "formal": False,
        "device": "cpu",
        "workers": 1,
        "out_root": "results",
        "scenarios": [{"name": "crossing", "n_aircraft": 2}],
        "methods": ["rule", "random"],
        "train_seeds": [0, 1],
        "eval_seeds": [10, 11],
        "train_seed_offset": 1000,
        "train_steps_by_scenario": {"crossing": 32},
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


def _write_protocol(tmp_path: Path, **overrides: Any) -> Any:
    path = tmp_path / "proto.yaml"
    path.write_text(
        yaml.safe_dump(_protocol_dict(**overrides), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return load_protocol(path)


def _fake_executor(
    proto: Any, spec: Any, run_dir: Any, *, device: str, resume: bool,
    checkpoint_every: int, protocol_path: str | None,
) -> dict[str, Any]:
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    ProgressRecord(
        status=STATUS_DONE,
        done_steps=32,
        attempts=1,
        device=device,
        protocol_sha256=proto.sha256(),
        run_key=spec.key(),
    ).save(path / "progress.json")
    atomic_write_json(path / "eval.json", {"metrics": {"episode_return": {"mean": 1.0, "std": 0.0}}})
    atomic_write_json(path / "train_history.json", [])
    return {}


def test_run_protocol_applies_shard_and_writes_shard_meta(tmp_path: Path) -> None:
    proto = _write_protocol(tmp_path)
    shard_keys: list[set[str]] = []
    for index in (0, 1):
        payload = runner.run_protocol(
            proto,
            shard_index=index,
            shard_count=2,
            isolated=False,
            executor=_fake_executor,
            run_root=tmp_path,
            out_path=tmp_path / f"shard{index}.json",
            meta_path=tmp_path / f"shard{index}_meta.json",
            log=None,
        )
        shard_keys.append({f"{r['scenario']}/{r['method']}/seed{r['seed']}" for r in payload["runs"]})
        meta = json.loads((tmp_path / f"shard{index}_meta.json").read_text(encoding="utf-8"))
        assert meta["shard"] == {"index": index, "count": 2}
        assert (tmp_path / f"shard{index}.json").exists()

    assert shard_keys[0].isdisjoint(shard_keys[1])
    assert shard_keys[0] | shard_keys[1] == {
        f"crossing/{method}/seed{seed}" for method in ("rule", "random") for seed in (0, 1)
    }


def test_run_protocol_concurrency_cap(tmp_path: Path) -> None:
    proto = _write_protocol(tmp_path)
    state = {"active": 0, "max_active": 0}
    lock = Lock()

    def concurrent_executor(*args: Any, **kwargs: Any) -> dict[str, Any]:
        with lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        try:
            time.sleep(0.05)
            return _fake_executor(*args, **kwargs)
        finally:
            with lock:
                state["active"] -= 1

    payload = runner.run_protocol(
        proto,
        isolated=False,
        max_workers=2,
        executor=concurrent_executor,
        run_root=tmp_path,
        out_path=tmp_path / "concurrent.json",
        meta_path=tmp_path / "concurrent_meta.json",
        log=None,
    )
    assert len(payload["runs"]) == 4
    assert state["max_active"] <= 2
    assert state["max_active"] > 1


def test_non_isolated_multiple_workers_rejected(tmp_path: Path) -> None:
    proto = _write_protocol(tmp_path)
    with pytest.raises(ValueError, match="isolated"):
        runner.run_protocol(
            proto,
            isolated=False,
            max_workers=2,
            run_root=tmp_path,
            out_path=tmp_path / "bad.json",
            meta_path=tmp_path / "bad_meta.json",
            log=None,
        )


def test_shard_resume_skips_done_runs(tmp_path: Path) -> None:
    proto = _write_protocol(tmp_path)
    kwargs: dict[str, Any] = {
        "shard_index": 0,
        "shard_count": 2,
        "isolated": False,
        "executor": _fake_executor,
        "run_root": tmp_path,
        "out_path": tmp_path / "resume0.json",
        "meta_path": tmp_path / "resume0_meta.json",
        "log": None,
    }
    first = runner.run_protocol(proto, **kwargs)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("done 分片不应再次执行")

    kwargs["executor"] = boom
    second = runner.run_protocol(proto, resume=True, **kwargs)
    assert first["runs"] == second["runs"]


def test_cli_shard_and_workers_flags() -> None:
    path = Path(__file__).resolve().parents[2] / "experiments" / "run_protocol.py"
    spec = importlib.util.spec_from_file_location("_exp_run_protocol_shard", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parser: argparse.ArgumentParser = module.build_parser()
    args = parser.parse_args(
        ["proto.yaml", "--shard", "2/4", "--workers", "3"]
    )
    assert args.shard == "2/4"
    assert args.workers == 3
    assert module.parse_shard(args.shard) == (1, 4)
