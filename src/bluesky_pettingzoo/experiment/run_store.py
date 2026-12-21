"""run 目录持久化：原子写、progress.json 与 checkpoint（train-003）。

设计要点：
- 所有文件写入走“临时文件 + 原子替换”，中断不会留下半截文件；
- ``progress.json`` 记录状态机、已完成 rollout 数与训练历史，是续训与汇总的唯一依据；
- ``checkpoint.pt`` 保存模型、优化器、配置、RNG 状态（torch / numpy / python）与进度，
  使续训与不中断运行逐位一致。
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_CHECKPOINTED = "checkpointed"
STATUS_EVALUATING = "evaluating"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_ABANDONED = "abandoned"
VALID_STATUSES: tuple[str, ...] = (
    STATUS_PENDING,
    STATUS_RUNNING,
    STATUS_CHECKPOINTED,
    STATUS_EVALUATING,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_ABANDONED,
)

RUN_FILES: tuple[str, ...] = (
    "config.json",
    "progress.json",
    "checkpoint.pt",
    "train_history.json",
    "eval.json",
    "run.log",
)


# ---------------------------------------------------------------- 原子写


def atomic_write_text(path: str | Path, text: str) -> None:
    """写临时文件后原子替换；失败时旧文件保持不变。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


def atomic_write_json(path: str | Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def atomic_torch_save(payload: Any, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


# ---------------------------------------------------------------- progress.json


@dataclass
class ProgressRecord:
    """单个 run 的进度与状态（与 progress.json 一一对应）。"""

    status: str = STATUS_PENDING
    done_rollouts: int = 0
    done_steps: int = 0
    history: list[dict[str, float]] = field(default_factory=list)
    attempts: int = 0
    device: str = "cpu"
    protocol_sha256: str = ""
    run_key: str = ""
    wall_time: float = 0.0
    error: str = ""
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProgressRecord:
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**known)

    def save(self, path: str | Path) -> None:
        self.updated_at = time.time()
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> ProgressRecord | None:
        p = Path(path)
        if not p.exists():
            return None
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


# ---------------------------------------------------------------- checkpoint


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict[str, Any]) -> None:
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "python" in state:
        random.setstate(state["python"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(trainer: Any, path: str | Path, *, extra: dict[str, Any] | None = None) -> None:
    """保存模型、优化器、配置、RNG 状态与进度（原子写）。"""
    payload = {
        "actor": trainer.actor.state_dict(),
        "critic": trainer.critic.state_dict() if trainer.critic is not None else None,
        "optimizer": trainer.optimizer.state_dict(),
        "state_rms": (
            trainer.state_rms.state_dict()
            if getattr(trainer, "state_rms", None) is not None
            else None
        ),
        "config": {
            "critic_input": trainer.critic_input,
            "k": trainer.k,
            "state_dim": trainer.state_dim,
            "gamma": trainer.gamma,
            "lam": trainer.lam,
            "clip_eps": trainer.clip_eps,
            "lr": trainer.lr,
            "epochs": trainer.epochs,
            "c_v": trainer.c_v,
            "c_e": trainer.c_e,
            "max_grad_norm": trainer.max_grad_norm,
            "minibatch_size": trainer.minibatch_size,
            "reward_scale": trainer.reward_scale,
            "critic_state_norm": getattr(trainer, "critic_state_norm", False),
            "state_norm_epsilon": getattr(trainer, "state_norm_epsilon", 1e-4),
            "state_norm_clip": getattr(trainer, "state_norm_clip", 10.0),
        },
        "rng": _rng_state(),
        "extra": dict(extra or {}),
    }
    atomic_torch_save(payload, path)


def load_checkpoint(trainer: Any, path: str | Path) -> dict[str, Any]:
    """加载 checkpoint：恢复模型、优化器、RNG 状态，返回 payload（含 extra）。"""
    payload: dict[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=False)
    trainer.actor.load_state_dict(payload["actor"])
    if trainer.critic is not None and payload.get("critic") is not None:
        trainer.critic.load_state_dict(payload["critic"])
    trainer.optimizer.load_state_dict(payload["optimizer"])
    saved_rms = payload.get("state_rms")
    if getattr(trainer, "state_rms", None) is not None and saved_rms is not None:
        trainer.state_rms.load_state_dict(saved_rms)
    _restore_rng(payload.get("rng") or {})
    return payload


def save_baseline_checkpoint(path: str | Path, method: str) -> None:
    """基线方法（random/rule）没有可训练参数，写一个标记 checkpoint 保持 run 目录齐整。"""
    atomic_torch_save({"kind": "baseline", "method": method, "trainable": False}, path)
