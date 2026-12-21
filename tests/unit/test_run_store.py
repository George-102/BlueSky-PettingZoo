"""run 目录持久化：原子写、progress.json 与 checkpoint（train-003）。"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.experiment import run_store
from bluesky_pettingzoo.experiment.run_store import (
    ProgressRecord,
    atomic_write_json,
    atomic_write_text,
    load_checkpoint,
    save_baseline_checkpoint,
    save_checkpoint,
)
from bluesky_pettingzoo.marl.ippo import IPPOTrainer


def test_atomic_write_text_and_json_replace_without_leftover_tmp(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "a.json"
    atomic_write_json(target, {"v": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 1}
    atomic_write_json(target, {"v": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 2}
    assert not list(target.parent.glob("*.tmp"))
    text_path = tmp_path / "b.txt"
    atomic_write_text(text_path, "hello")
    assert text_path.read_text(encoding="utf-8") == "hello"


def test_failed_atomic_write_keeps_old_content(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "a.json"
    atomic_write_json(target, {"v": 1})

    def boom(src: Any, dst: Any) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(run_store.os, "replace", boom)
    with pytest.raises(OSError, match="replace failed"):
        atomic_write_json(target, {"v": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 1}


def test_progress_record_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "progress.json"
    assert ProgressRecord.load(path) is None
    rec = ProgressRecord(
        status="checkpointed",
        done_rollouts=2,
        done_steps=2048,
        history=[{"total_loss": 0.5, "steps": 1024.0}],
        attempts=1,
        device="cpu",
        protocol_sha256="abc",
        run_key="exp/crossing/ippo/seed0",
        wall_time=12.5,
    )
    rec.save(path)
    loaded = ProgressRecord.load(path)
    assert loaded is not None
    assert loaded.status == "checkpointed"
    assert loaded.done_rollouts == 2
    assert loaded.done_steps == 2048
    assert loaded.history == [{"total_loss": 0.5, "steps": 1024.0}]
    assert loaded.attempts == 1
    assert loaded.protocol_sha256 == "abc"
    assert loaded.run_key == "exp/crossing/ippo/seed0"
    assert loaded.wall_time == 12.5
    assert loaded.updated_at > 0


def _make_trainer() -> tuple[BlueSkyParallelEnv, IPPOTrainer]:
    cfg = {
        "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
        "termination": {"los_tolerance": 100.0},
    }
    env = BlueSkyParallelEnv(engine="fake", config=cfg)
    trainer = IPPOTrainer(
        env=env, hidden=[8, 8], epochs=1, minibatch_size=8, lr=0.001,
        seed=0, reward_scale=0.02, device="cpu",
    )
    return env, trainer


def test_checkpoint_roundtrip_restores_model_optimizer_and_rng(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoint.pt"
    env, trainer = _make_trainer()
    try:
        buf = trainer.collect(32, seed=1000)
        trainer.update(buf)
        save_checkpoint(trainer, ckpt, extra={"done_steps": 32, "done_rollouts": 1})
        assert ckpt.exists()
        assert not list(tmp_path.glob("*.tmp"))
        torch_draws = torch.rand(4)
        numpy_draws = np.random.rand(3)
        python_draws = [random.random() for _ in range(3)]
        actor_ref = {k: v.clone() for k, v in trainer.actor.state_dict().items()}

        env2, trainer2 = _make_trainer()
        try:
            payload = load_checkpoint(trainer2, ckpt)
            assert payload["extra"]["done_steps"] == 32
            for key, value in trainer2.actor.state_dict().items():
                assert torch.equal(value, actor_ref[key])
            assert len(trainer2.optimizer.state_dict()["state"]) > 0
            assert torch.equal(torch.rand(4), torch_draws)
            assert np.array_equal(np.random.rand(3), numpy_draws)
            assert [random.random() for _ in range(3)] == python_draws
        finally:
            env2.close()
    finally:
        env.close()


def test_baseline_checkpoint_marker_is_torch_readable(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoint.pt"
    save_baseline_checkpoint(ckpt, "rule")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert payload == {"kind": "baseline", "method": "rule", "trainable": False}
