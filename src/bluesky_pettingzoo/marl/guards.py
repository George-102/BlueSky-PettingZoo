"""PPO 训练数值护栏（marl-006）。

护栏只做两件事：
1. 对 loss / value / advantages / returns / entropy 等关键量做有限性与量级检查；
2. 记录奖励缩放、观测越界与梯度裁剪前后的统计量。

触发时抛 ``TrainingGuardError``，由实验 runner 把 run 标记为 failed 并写出 guard.json。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

MAX_ABS_VALUE = 1e6
# D20 修订（2026-12-21，真实引擎 Tier B 实测）：原阈值 100 属误熔断——
# `merging/mappo/seed0` 在第 7 个 rollout 出现单批次梯度尖峰 965.58、
# `dense/mappo/seed2` 出现 136.06，两处熔断前的训练历史均健康
# （grad_norm≈0.43、value_loss 0.01~0.04、entropy 稳定、无 NaN），
# 且 PPO 自身已按 max_grad_norm=0.5 裁剪。阈值上调到 1e4 后只捕捉真正的发散。
MAX_GRAD_NORM_BEFORE_CLIP = 1e4
OBS_BOUND = 10.0


class TrainingGuardError(RuntimeError):
    """训练数值异常熔断。"""

    def __init__(self, metric: str, value: float, detail: dict[str, Any] | None = None) -> None:
        self.metric = str(metric)
        self.value = float(value)
        self.detail = dict(detail or {})
        super().__init__(f"训练数值护栏触发: {self.metric}={self.value}")

    def to_dict(self) -> dict[str, Any]:
        value: Any = self.value
        if not np.isfinite(self.value):
            value = str(self.value)
        return {
            "metric": self.metric,
            "value": value,
            "detail": self.detail,
        }


def _as_array(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def assert_finite(name: str, value: Any) -> None:
    """出现 nan/inf 即熔断；空数组视为通过。"""
    arr = _as_array(value)
    if arr.size == 0:
        return
    finite = np.isfinite(arr)
    if not finite.all():
        flat = arr.reshape(-1)
        bad = flat[int(np.argmax(~finite.reshape(-1)))]
        raise TrainingGuardError(
            name,
            float(bad),
            {"nonfinite_count": int((~finite).sum()), "size": int(arr.size)},
        )


def assert_bounded(name: str, value: Any, limit: float = MAX_ABS_VALUE) -> None:
    """关键量绝对值超过 limit 即熔断；空数组视为通过。"""
    arr = _as_array(value)
    if arr.size == 0:
        return
    max_abs = float(np.max(np.abs(arr.astype(np.float64))))
    if not np.isfinite(max_abs) or max_abs > limit:
        raise TrainingGuardError(f"{name}_abs_max", max_abs, {"limit": float(limit)})


def checked_float(name: str, value: Any, limit: float = MAX_ABS_VALUE) -> float:
    """标量版的有限性 + 量级检查，返回可用于训练历史的普通 float。"""
    arr = _as_array(value)
    if arr.size == 0:
        raise TrainingGuardError(name, 0.0, {"reason": "empty scalar"})
    scalar = float(arr.reshape(-1)[0])
    assert_finite(name, scalar)
    assert_bounded(name, scalar, limit)
    return scalar


def buffer_guard_stats(
    buffer: Any, reward_scale: float, obs_bound: float = OBS_BOUND
) -> dict[str, float]:
    """统计奖励缩放与观测越界情况，并对奖励/观测做有限性断言。"""
    ptr = int(getattr(buffer, "ptr", 0))
    valid = np.asarray(buffer.valid[:ptr], dtype=bool)
    rewards = np.asarray(buffer.rewards[:ptr], dtype=np.float64)[valid]
    assert_finite("rewards_scaled", rewards)
    assert_bounded("rewards_scaled", rewards)

    reward_abs_max = float(np.max(np.abs(rewards))) if rewards.size else 0.0
    obs_abs_max = 0.0
    obs_out_of_range_count = 0
    if valid.any():
        own = np.asarray(buffer.obs_own[:ptr], dtype=np.float64)[valid]
        neighbors = np.asarray(buffer.obs_neighbors[:ptr], dtype=np.float64)[valid]
        mask = np.asarray(buffer.obs_neighbor_mask[:ptr], dtype=np.float64)[valid]
        obs = np.concatenate(
            (own.reshape(len(own), -1), neighbors.reshape(len(neighbors), -1), mask.reshape(len(mask), -1)),
            axis=1,
        )
        assert_finite("observations", obs)
        obs_abs_max = float(np.max(np.abs(obs)))
        obs_out_of_range_count = int(np.count_nonzero(np.abs(obs) > obs_bound))

    return {
        "reward_scale": float(reward_scale),
        "reward_scaled_abs_max": reward_abs_max,
        "reward_nonfinite_count": int((~np.isfinite(rewards)).sum()),
        "obs_abs_max": obs_abs_max,
        "obs_out_of_range_count": float(obs_out_of_range_count),
        "obs_bound": float(obs_bound),
    }


def gradient_guard(
    params: list[torch.nn.Parameter], max_grad_norm: float
) -> tuple[float, float]:
    """裁剪梯度并返回（裁剪前范数，裁剪后范数）。"""
    grads = [p for p in params if p.grad is not None]
    if not grads:
        return 0.0, 0.0
    before_tensor = torch.nn.utils.clip_grad_norm_(grads, max_grad_norm)
    before = float(before_tensor)
    assert_finite("grad_norm_before", before)
    assert_bounded("grad_norm_before", before, MAX_GRAD_NORM_BEFORE_CLIP)

    squared = None
    for p in grads:
        assert p.grad is not None
        norm_sq = torch.sum(p.grad.detach().float() ** 2)
        squared = norm_sq if squared is None else squared + norm_sq
    after = float(torch.sqrt(squared)) if squared is not None else 0.0
    assert_finite("grad_norm_after", after)
    assert_bounded("grad_norm_after", after, max_grad_norm + 1e-6)
    return before, after
