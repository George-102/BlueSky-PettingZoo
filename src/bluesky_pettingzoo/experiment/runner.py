"""实验编排：按协议逐 run 训练/评估并汇总（train-002）。

职责边界：
- 读协议（``ExperimentProtocol``）并展开 run（``RunSpec``）；
- 对单个 run：构造环境 → 训练（IPPO/MAPPO）或仅评估（Random/Rule）→ 汇总指标；
- 写出结果 JSON 与 run_meta（含硬件指纹）；
- 不做分片调度、checkpoint 与续训（分别由 train-005 / train-003 负责）。
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bluesky_pettingzoo.baselines.random_policy import RandomPolicy
from bluesky_pettingzoo.baselines.rule_based import RuleBasedPolicy
from bluesky_pettingzoo.config.protocol import ExperimentProtocol, RunSpec
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.evaluation.evaluator import Evaluator
from bluesky_pettingzoo.evaluation.run_meta import (
    collect_protocol_meta,
    require_run_meta,
    write_run_meta,
)
from bluesky_pettingzoo.marl.ippo import IPPOTrainer
from bluesky_pettingzoo.marl.mappo import MAPPOTrainer
from bluesky_pettingzoo.marl.ppo import run_training

TRAINED_METHODS: tuple[str, ...] = ("ippo", "mappo")
SUMMARY_KEYS: tuple[str, ...] = (
    "collision_count",
    "los_count",
    "conflict_rate",
    "task_completion_rate",
    "avg_flight_time",
    "episode_return",
    "env_steps_per_sec",
)


def _metrics_summary(agg: dict[str, Any]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key in SUMMARY_KEYS:
        if key in agg:
            out[key] = {"mean": float(agg[key]["mean"]), "std": float(agg[key]["std"])}
    return out


def run_config(protocol: ExperimentProtocol, spec: RunSpec) -> dict[str, Any]:
    """由协议与 run 规格构造环境配置（与 v0.1.0 的 e4_marl.py 口径一致）。"""
    scenario = next(s for s in protocol.scenarios if s.name == spec.scenario)
    cfg: dict[str, Any] = {
        "scenario": {"name": scenario.name, "n_aircraft": scenario.n_aircraft, "seed": spec.seed},
        "termination": {"los_tolerance": 100.0},
    }
    for section, values in scenario.overrides.items():
        if isinstance(values, dict):
            cfg.setdefault(section, {}).update(values)
        else:
            cfg[section] = values
    return cfg


def ensure_device_available(device: str) -> None:
    """在启动训练前检查设备可用性，避免跑到一半才失败。"""
    if device == "cpu":
        return
    if device != "cuda":
        raise ValueError(f"未知设备: {device!r}，允许 ['cpu', 'cuda']")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "--device cuda 被请求，但 torch 未检测到可用 CUDA 设备"
            f"（torch={torch.__version__}, cuda={torch.version.cuda}）；"
            "请安装 CUDA 版 torch 或改用 --device cpu"
        )


def run_one(
    protocol: ExperimentProtocol,
    spec: RunSpec,
    *,
    device: str | None = None,
    log: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """执行单个 run：训练（ippo/mappo）或仅评估（random/rule），返回结果字典。"""
    device = device or spec.device
    ensure_device_available(device)
    cfg = run_config(protocol, spec)
    env = BlueSkyParallelEnv(engine=protocol.engine, config=cfg)
    started = time.perf_counter()
    try:
        train_hist: list[dict[str, float]] = []
        if spec.method in TRAINED_METHODS:
            trainer_cls = IPPOTrainer if spec.method == "ippo" else MAPPOTrainer
            trainer = trainer_cls(env=env, device=device, seed=spec.seed, **protocol.trainer)
            hist = run_training(
                trainer,
                total_steps=spec.train_steps,
                rollout_steps=protocol.rollout_steps,
                seed=protocol.train_seed_offset + spec.seed,
            )
            train_hist = [{k: float(v) for k, v in h.items()} for h in hist["history"]]
            agg = trainer.evaluate(env=env, seeds=list(protocol.eval_seeds))["aggregate"]
        elif spec.method in ("random", "rule"):
            policy = RandomPolicy(spec.seed) if spec.method == "random" else RuleBasedPolicy()
            ev = Evaluator(config=cfg, engine=protocol.engine, seeds=list(protocol.eval_seeds))
            agg = ev.aggregate(ev.run(env=env, policy=policy))
        else:
            raise ValueError(f"未知方法: {spec.method!r}")
    finally:
        env.close()
    wall = time.perf_counter() - started
    result: dict[str, Any] = {
        "scenario": spec.scenario,
        "method": spec.method,
        "seed": spec.seed,
        "device": device,
        "metrics": _metrics_summary(agg),
        "training_history": train_hist,
        "wall_time": float(wall),
    }
    if log is not None:
        ret = result["metrics"].get("episode_return", {}).get("mean", 0.0)
        comp = result["metrics"].get("task_completion_rate", {}).get("mean", 0.0)
        log(
            f"{spec.scenario:8s} {spec.method:6s} seed={spec.seed} "
            f"ret={ret:.2f} comp={comp:.2f} wall={wall:.1f}s device={device}"
        )
    return result


def select_runs(
    protocol: ExperimentProtocol,
    *,
    scenarios: list[str] | None = None,
    methods: list[str] | None = None,
    max_runs: int | None = None,
) -> list[RunSpec]:
    runs = protocol.expand_runs()
    if scenarios:
        runs = [r for r in runs if r.scenario in set(scenarios)]
    if methods:
        runs = [r for r in runs if r.method in set(methods)]
    if max_runs is not None and max_runs > 0:
        runs = runs[:max_runs]
    return runs


def run_protocol(
    protocol: ExperimentProtocol,
    *,
    device: str | None = None,
    scenarios: list[str] | None = None,
    methods: list[str] | None = None,
    max_runs: int | None = None,
    out_path: str | Path | None = None,
    meta_path: str | Path | None = None,
    log: Callable[..., None] | None = print,
) -> dict[str, Any]:
    """按协议执行选中的 run，写出结果 JSON 与 run_meta，返回结果载荷。"""
    device = device or protocol.device
    ensure_device_available(device)
    runs = select_runs(protocol, scenarios=scenarios, methods=methods, max_runs=max_runs)
    if not runs:
        raise ValueError("没有可执行的 run（过滤条件为空）")

    out = Path(out_path) if out_path else Path(protocol.out_root) / f"{protocol.name}.json"
    meta_out = (
        Path(meta_path) if meta_path else out.parent / f"{protocol.name}_run_meta.json"
    )

    results: list[dict[str, Any]] = []
    for spec in runs:
        results.append(run_one(protocol, spec, device=device, log=log))

    payload: dict[str, Any] = {
        "config": protocol.to_dict(),
        "protocol_sha256": protocol.sha256(),
        "runs": results,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    overrides = {
        "device": device,
        "scenarios": scenarios or [],
        "methods": methods or [],
        "max_runs": max_runs,
    }
    meta = collect_protocol_meta(
        protocol,
        device=device,
        shard_index=0,
        shard_count=1,
        overrides=overrides,
    )
    write_run_meta(meta, meta_out)
    require_run_meta(meta_out)  # 汇总前自检：字段不全或写入失败即抛错
    return payload
