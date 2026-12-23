"""实验编排：按协议逐 run 训练/评估并汇总（train-002 / train-003 / train-006）。

职责边界：
- 读协议（``ExperimentProtocol``）并展开 run（``RunSpec``）；
- 单 run：独立目录落盘（config/progress/checkpoint/train_history/eval/run.log），
  支持断点续训、跳过已完成 run、失败重试与放弃；
- run 隔离：每个 run 在独立子进程执行（``isolated=True``），互不影响；
- 写出结果 JSON 与 run_meta（含协议哈希、种子、shard、硬件指纹）并在汇总前自检；
- 分片调度与轨迹级采样分别由 train-005 / train-004 负责。
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bluesky_pettingzoo.baselines.random_policy import RandomPolicy
from bluesky_pettingzoo.baselines.rule_based import RuleBasedPolicy
from bluesky_pettingzoo.config.protocol import ExperimentProtocol, RunSpec, load_protocol
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.evaluation.evaluator import Evaluator
from bluesky_pettingzoo.evaluation.run_meta import (
    collect_protocol_meta,
    require_run_meta,
    write_run_meta,
)
from bluesky_pettingzoo.experiment.eval_perseed import per_seed_metrics
from bluesky_pettingzoo.experiment.guard import (
    ResourceLimitError,
    RunGuard,
    RunLimits,
)
from bluesky_pettingzoo.experiment.run_store import (
    STATUS_ABANDONED,
    STATUS_CHECKPOINTED,
    STATUS_DONE,
    STATUS_EVALUATING,
    STATUS_FAILED,
    STATUS_RUNNING,
    ProgressRecord,
    atomic_write_json,
    load_checkpoint,
    save_baseline_checkpoint,
    save_checkpoint,
)
from bluesky_pettingzoo.marl.guards import TrainingGuardError
from bluesky_pettingzoo.marl.ippo import IPPOTrainer
from bluesky_pettingzoo.marl.mappo import MAPPOTrainer
from bluesky_pettingzoo.marl.ppo import PPOTrainer, run_training

TRAINED_METHODS: tuple[str, ...] = ("ippo", "mappo", "mappo_norm")
BASELINE_METHODS: tuple[str, ...] = ("random", "rule")
ALL_METHODS: tuple[str, ...] = TRAINED_METHODS + BASELINE_METHODS
SUMMARY_KEYS: tuple[str, ...] = (
    "collision_count",
    "los_count",
    "conflict_rate",
    "task_completion_rate",
    "avg_flight_time",
    "episode_return",
    "env_steps_per_sec",
)

Executor = Callable[..., dict[str, Any]]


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


def build_trainer(
    method: str,
    protocol: ExperimentProtocol,
    env: BlueSkyParallelEnv,
    device: str,
    seed: int,
) -> PPOTrainer:
    """按方法构造训练器；mappo_norm 是 MAPPO + 集中式 Critic 状态归一化。"""
    opts = dict(protocol.trainer)
    if method == "ippo":
        return IPPOTrainer(env=env, device=device, seed=seed, **opts)
    if method == "mappo":
        return MAPPOTrainer(env=env, device=device, seed=seed, critic_state_norm=False, **opts)
    if method == "mappo_norm":
        return MAPPOTrainer(env=env, device=device, seed=seed, critic_state_norm=True, **opts)
    raise ValueError(f"未知可训练方法: {method!r}")


def select_runs(
    protocol: ExperimentProtocol,
    *,
    scenarios: list[str] | None = None,
    methods: list[str] | None = None,
    train_seeds: list[int] | None = None,
    max_runs: int | None = None,
) -> list[RunSpec]:
    runs = protocol.expand_runs()
    if scenarios:
        runs = [r for r in runs if r.scenario in set(scenarios)]
    if methods:
        runs = [r for r in runs if r.method in set(methods)]
    if train_seeds:
        runs = [r for r in runs if r.seed in set(train_seeds)]
    if max_runs is not None and max_runs > 0:
        runs = runs[:max_runs]
    return runs


def shard_runs(
    runs: Sequence[RunSpec], shard_index: int, shard_count: int
) -> list[RunSpec]:
    """按 run 序号取模分片；不同 shard 的并集等于全集且交集为空。"""
    if shard_count < 1:
        raise ValueError(f"shard_count 必须 >= 1，得到 {shard_count}")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(
            f"shard_index 必须满足 0 <= index < count，得到 {shard_index}/{shard_count}"
        )
    return [run for i, run in enumerate(runs) if i % shard_count == shard_index]


def validate_workers(workers: int | None) -> int:
    """并发数必须为正且不超过 CPU 核数（无法探测 CPU 时不设上限）。"""
    value = 1 if workers is None else int(workers)
    if value < 1:
        raise ValueError(f"并发数必须 >= 1，得到 {value}")
    cpu_count = os.cpu_count()
    if cpu_count is not None and value > cpu_count:
        raise ValueError(f"并发数 {value} 超过 CPU 核数 {cpu_count}")
    return value


# ---------------------------------------------------------------- 单 run 执行


def _load_run_result(run_dir: Path, spec: RunSpec) -> dict[str, Any]:
    payload = json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    history = json.loads((run_dir / "train_history.json").read_text(encoding="utf-8"))
    prog = ProgressRecord.load(run_dir / "progress.json")
    return {
        "scenario": spec.scenario,
        "method": spec.method,
        "seed": spec.seed,
        "device": prog.device if prog is not None else spec.device,
        "metrics": metrics,
        "per_seed": payload.get("per_seed", {}),
        "eval_seeds": payload.get("eval_seeds", []),
        "training_history": history,
        "wall_time": float(prog.wall_time) if prog is not None else 0.0,
    }


def execute_run(
    protocol: ExperimentProtocol,
    spec: RunSpec,
    *,
    device: str | None = None,
    run_dir: str | Path | None = None,
    resume: bool = False,
    checkpoint_every: int = 1,
    log: Callable[..., None] | None = None,
    limits: RunLimits | None = None,
) -> dict[str, Any]:
    """执行单个 run 并落盘到 run 目录；resume=True 时跳过 done 或从 checkpoint 续训。

    ``limits`` 为可选资源守护（train-008）：步数/超时熔断、内存采样与日志轮转；
    默认 ``RunLimits()``，全部关闭，不改变既有 run 行为。
    """
    device = device or spec.device
    ensure_device_available(device)
    if spec.method not in ALL_METHODS:
        raise ValueError(f"未知方法: {spec.method!r}")

    target = Path(run_dir) if run_dir is not None else spec.run_dir(protocol.out_root)
    target.mkdir(parents=True, exist_ok=True)
    sha = protocol.sha256()
    progress_path = target / "progress.json"
    ckpt_path = target / "checkpoint.pt"
    guard = RunGuard(limits or RunLimits(), target)

    def _log(msg: str) -> None:
        guard.log(msg)
        if log is not None:
            log(f"{spec.key()} {msg}")

    previous = ProgressRecord.load(progress_path) if resume else None
    if previous is not None and previous.protocol_sha256 not in ("", sha):
        raise ValueError(
            f"{spec.key()}: progress.json 的协议哈希 {previous.protocol_sha256[:12]}… "
            f"与当前协议 {sha[:12]}… 不一致，拒绝续训"
        )
    if previous is not None and previous.status == STATUS_DONE and ckpt_path.exists():
        _log("status=done 且 checkpoint 存在，跳过")
        return _load_run_result(target, spec)
    if previous is not None and previous.status == STATUS_DONE and not ckpt_path.exists():
        _log("status=done 但 checkpoint 缺失，从 0 重训以重建 checkpoint")

    cfg = run_config(protocol, spec)
    atomic_write_json(
        target / "config.json",
        {
            "run_key": spec.key(),
            "exp": spec.exp,
            "scenario": spec.scenario,
            "method": spec.method,
            "seed": spec.seed,
            "train_steps": spec.train_steps,
            "device": device,
            "protocol_sha256": sha,
            "rollout_steps": protocol.rollout_steps,
            "train_seed_offset": protocol.train_seed_offset,
            "trainer": dict(protocol.trainer),
            "eval_seeds": list(protocol.eval_seeds),
            "env_config": cfg,
        },
    )

    resume_training = previous is not None and ckpt_path.exists() and previous.done_steps > 0
    progress = ProgressRecord(
        status=STATUS_RUNNING,
        attempts=(previous.attempts if previous is not None else 0) + 1,
        device=device,
        protocol_sha256=sha,
        run_key=spec.key(),
    )
    if resume_training and previous is not None:
        progress.done_rollouts = previous.done_rollouts
        progress.done_steps = previous.done_steps
        progress.history = list(previous.history)
        progress.wall_time = previous.wall_time
    elif previous is not None:
        _log("checkpoint 缺失或无效，忽略旧进度并从 0 开始")
    progress.save(progress_path)
    _log(
        f"start attempt={progress.attempts} resume={resume_training} "
        f"done_steps={progress.done_steps}/{spec.train_steps} device={device}"
    )

    started = time.perf_counter()
    # run 级固定随机源：torch / numpy / python 都按 run 种子初始化，
    # 保证同一 run 在全新进程、同进程多次运行与断点续训三种情形下逐位一致
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    torch.manual_seed(spec.seed)
    env = BlueSkyParallelEnv(engine=protocol.engine, config=cfg)
    try:
        train_hist: list[dict[str, float]] = []
        if spec.method in TRAINED_METHODS:
            trainer = build_trainer(spec.method, protocol, env, device, spec.seed)
            if resume_training:
                payload = load_checkpoint(trainer, ckpt_path)
                extra = payload.get("extra") or {}
                progress.done_rollouts = int(extra.get("done_rollouts", progress.done_rollouts))
                progress.done_steps = int(extra.get("done_steps", progress.done_steps))
                saved_history = extra.get("history")
                if saved_history:
                    progress.history = [{k: float(v) for k, v in h.items()} for h in saved_history]
                _log(
                    f"从 checkpoint 恢复 done_rollouts={progress.done_rollouts} "
                    f"done_steps={progress.done_steps}"
                )

            def _on_rollout(
                rollout_idx: int, done_steps: int, history: list[dict[str, float]]
            ) -> None:
                progress.status = STATUS_CHECKPOINTED
                progress.done_rollouts = rollout_idx
                progress.done_steps = done_steps
                progress.history = [{k: float(v) for k, v in h.items()} for h in history]
                progress.save(progress_path)
                if (
                    checkpoint_every > 0 and rollout_idx % checkpoint_every == 0
                ) or done_steps >= spec.train_steps:
                    save_checkpoint(
                        trainer,
                        ckpt_path,
                        extra={
                            "done_rollouts": rollout_idx,
                            "done_steps": done_steps,
                            "history": progress.history,
                            "run_key": spec.key(),
                            "protocol_sha256": sha,
                        },
                    )
                _log(f"rollout {rollout_idx} done_steps={done_steps}")
                # 资源守护（train-008）：内存采样与步数/超时熔断都在 rollout 边界，
                # checkpoint 已先落盘，熔断后现场可直接续训。
                elapsed = time.perf_counter() - started
                guard.sample_memory(done_steps=done_steps, elapsed=elapsed)
                guard.check(done_steps=done_steps, elapsed=elapsed)
                # 冒烟/调试钩子：在指定 rollout 的 checkpoint 落盘后模拟中断（Ctrl+C）
                limit_raw = os.environ.get("BPZ_INTERRUPT_AFTER_ROLLOUTS", "").strip()
                if limit_raw and rollout_idx >= int(limit_raw):
                    raise KeyboardInterrupt(
                        f"simulated interruption after rollout {rollout_idx} "
                        f"(BPZ_INTERRUPT_AFTER_ROLLOUTS={limit_raw})"
                    )

            hist = run_training(
                trainer,
                total_steps=spec.train_steps,
                rollout_steps=protocol.rollout_steps,
                seed=protocol.train_seed_offset + spec.seed,
                start_done_steps=progress.done_steps,
                history=list(progress.history),
                on_rollout=_on_rollout,
                sampler_workers=protocol.sampler_workers,
            )
            train_hist = [{k: float(v) for k, v in h.items()} for h in hist["history"]]
            progress.status = STATUS_EVALUATING
            progress.save(progress_path)
            _log("训练完成，从最终 checkpoint 重载策略后开始评估")
            load_checkpoint(trainer, ckpt_path)
            eval_result = trainer.evaluate(
                env=env, seeds=list(protocol.eval_seeds), engine=protocol.engine
            )
            agg = eval_result["aggregate"]
            records = eval_result["records"]
        else:
            policy: Any = RandomPolicy(spec.seed) if spec.method == "random" else RuleBasedPolicy()
            ev = Evaluator(config=cfg, engine=protocol.engine, seeds=list(protocol.eval_seeds))
            records = ev.run(env=env, policy=policy)
            agg = ev.aggregate(records)
            save_baseline_checkpoint(ckpt_path, spec.method)
            progress.status = STATUS_EVALUATING
            progress.save(progress_path)
            _log("基线评估完成")
    except BaseException as exc:
        progress.status = STATUS_FAILED
        progress.error = f"{type(exc).__name__}: {exc}"
        progress.wall_time += time.perf_counter() - started
        progress.save(progress_path)
        if isinstance(exc, TrainingGuardError):
            atomic_write_json(
                target / "guard.json",
                {
                    "run_key": spec.key(),
                    "protocol_sha256": sha,
                    "attempt": progress.attempts,
                    "done_rollouts": progress.done_rollouts,
                    "done_steps": progress.done_steps,
                    "history_tail": progress.history[-5:],
                    "error": exc.to_dict(),
                },
            )
            _log(f"guard 熔断: metric={exc.metric} value={exc.value}")
        elif isinstance(exc, ResourceLimitError):
            atomic_write_json(
                target / "guard.json",
                {
                    "run_key": spec.key(),
                    "protocol_sha256": sha,
                    "attempt": progress.attempts,
                    "done_rollouts": progress.done_rollouts,
                    "done_steps": progress.done_steps,
                    "history_tail": progress.history[-5:],
                    "error": exc.to_dict(),
                },
            )
            guard.flush_resource(run_key=spec.key())
            _log(f"资源守护熔断: reason={exc.reason}")
        _log(f"失败: {progress.error}")
        raise
    finally:
        env.close()

    summary = _metrics_summary(agg)
    per_seed = per_seed_metrics(records, list(protocol.eval_seeds))
    atomic_write_json(
        target / "eval.json",
        {
            "metrics": summary,
            "eval_seeds": list(protocol.eval_seeds),
            "per_seed": per_seed,
            "per_seed_eval_seeds": list(protocol.eval_seeds),
        },
    )
    atomic_write_json(target / "train_history.json", train_hist)
    if guard.limits.memory_sample_every:
        guard.flush_resource(run_key=spec.key())
    progress.status = STATUS_DONE
    progress.error = ""
    progress.wall_time += time.perf_counter() - started
    progress.save(progress_path)
    ret = summary.get("episode_return", {}).get("mean", 0.0)
    _log(f"done wall={progress.wall_time:.1f}s episode_return={ret:.2f}")
    return {
        "scenario": spec.scenario,
        "method": spec.method,
        "seed": spec.seed,
        "device": device,
        "metrics": summary,
        "per_seed": per_seed,
        "training_history": train_hist,
        "wall_time": float(progress.wall_time),
    }


def evaluate_checkpoint(
    protocol: ExperimentProtocol,
    spec: RunSpec,
    checkpoint: str | Path,
    *,
    device: str,
    engine: str | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """用固定评估种子从 checkpoint 评估；策略参数与状态归一化统计量均来自同一 checkpoint。"""
    ensure_device_available(device)
    engine = engine or protocol.engine
    cfg = run_config(protocol, spec)
    env = BlueSkyParallelEnv(engine=engine, config=cfg)
    try:
        trainer = build_trainer(spec.method, protocol, env, device, spec.seed)
        load_checkpoint(trainer, checkpoint)
        return trainer.evaluate(
            env=env, seeds=list(seeds or protocol.eval_seeds), engine=engine
        )
    finally:
        env.close()


def compare_eval_devices(
    protocol: ExperimentProtocol,
    spec: RunSpec,
    checkpoint: str | Path,
    *,
    devices: tuple[str, ...] = ("cpu", "cuda"),
    tolerance: float = 1e-4,
    engine: str | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """比较同一 checkpoint 在不同设备上的确定性评估指标。"""
    metrics: dict[str, dict[str, float]] = {}
    for device in devices:
        aggregate = evaluate_checkpoint(
            protocol, spec, checkpoint, device=device, engine=engine, seeds=seeds
        )["aggregate"]
        metrics[device] = {
            key: float(aggregate[key]["mean"])
            for key in SUMMARY_KEYS
            if key in aggregate and key != "env_steps_per_sec"
        }
    keys = sorted(set.intersection(*(set(m) for m in metrics.values()))) if metrics else []
    per_metric: dict[str, float] = (
        {
            key: max(abs(metrics[d][key] - metrics[devices[0]][key]) for d in devices[1:])
            for key in keys
        }
        if len(devices) > 1
        else {}
    )
    max_diff = max(per_metric.values(), default=0.0)
    return {
        "devices": list(devices),
        "metrics": metrics,
        "per_metric_max_abs_diff": per_metric,
        "max_abs_diff": max_diff,
        "tolerance": float(tolerance),
        "within_tolerance": bool(max_diff <= tolerance),
    }


def run_one(
    protocol: ExperimentProtocol,
    spec: RunSpec,
    *,
    device: str | None = None,
    log: Callable[..., None] | None = None,
    run_dir: str | Path | None = None,
) -> dict[str, Any]:
    """单 run 执行；未指定 run_dir 时使用临时目录，不污染正式 results。"""
    if run_dir is not None:
        return execute_run(protocol, spec, device=device, run_dir=run_dir, log=log)
    with tempfile.TemporaryDirectory(prefix="bpz_run_") as tmp:
        return execute_run(protocol, spec, device=device, run_dir=Path(tmp), log=log)


# ---------------------------------------------------------------- 协议级编排


def _child_entry(
    protocol_path: str, run_key: str, device: str, run_dir: str, resume: bool,
    checkpoint_every: int, limits: RunLimits | None = None,
) -> None:
    """子进程入口：加载协议、定位 run 并执行（每个 run 独立进程与独立引擎实例）。"""
    protocol = load_protocol(protocol_path)
    spec = next((r for r in protocol.expand_runs() if r.key() == run_key), None)
    if spec is None:
        raise RuntimeError(f"run_key 不存在: {run_key}")
    execute_run(
        protocol, spec, device=device, run_dir=Path(run_dir), resume=resume,
        checkpoint_every=checkpoint_every, log=None, limits=limits,
    )


def _mark_abandoned(
    run_dir: Path, spec: RunSpec, device: str, error: str, sha: str,
    log: Callable[..., None] | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    prog = ProgressRecord.load(run_dir / "progress.json")
    if prog is None:
        prog = ProgressRecord(run_key=spec.key(), device=device, protocol_sha256=sha)
    prog.status = STATUS_ABANDONED
    prog.error = error
    prog.run_key = spec.key()
    prog.device = device
    if not prog.protocol_sha256:
        prog.protocol_sha256 = sha
    prog.save(run_dir / "progress.json")
    if log is not None:
        log(f"[abandoned] {spec.key()}: {error}")


def run_protocol(
    protocol: ExperimentProtocol,
    *,
    device: str | None = None,
    scenarios: list[str] | None = None,
    methods: list[str] | None = None,
    train_seeds: list[int] | None = None,
    max_runs: int | None = None,
    out_path: str | Path | None = None,
    meta_path: str | Path | None = None,
    run_root: str | Path | None = None,
    resume: bool = False,
    isolated: bool = True,
    max_retries: int = 0,
    checkpoint_every: int = 1,
    shard_index: int = 0,
    shard_count: int = 1,
    max_workers: int | None = None,
    executor: Executor | None = None,
    log: Callable[..., None] | None = print,
    limits: RunLimits | None = None,
) -> dict[str, Any]:
    """按协议执行选中的 run：隔离执行、失败重试、续训跳过，全部 done 后才写汇总与 run_meta。"""
    device = device or protocol.device
    ensure_device_available(device)
    runs = shard_runs(
        select_runs(
            protocol,
            scenarios=scenarios,
            methods=methods,
            train_seeds=train_seeds,
            max_runs=max_runs,
        ),
        shard_index,
        shard_count,
    )
    if not runs:
        raise ValueError(
            f"分片 {shard_index+1}/{shard_count} 没有可执行 run（过滤条件为空或分片越界）"
        )
    workers = validate_workers(max_workers if max_workers is not None else protocol.workers)
    if workers > 1 and not isolated and executor is None:
        raise ValueError("并发执行要求每个 run 独立子进程（isolated=True）或提供自定义 executor")

    base_out = Path(protocol.out_root) / f"{protocol.name}.json"
    shard_suffix = f".shard{shard_index + 1}of{shard_count}" if shard_count > 1 else ""
    out = (
        Path(out_path)
        if out_path
        else base_out.with_name(f"{base_out.stem}{shard_suffix}{base_out.suffix}")
    )
    meta_out = (
        Path(meta_path)
        if meta_path
        else out.parent / f"{protocol.name}_run_meta{shard_suffix}.json"
    )
    root = Path(run_root) if run_root is not None else out.parent
    protocol_path = protocol.source_path
    sha = protocol.sha256()

    if executor is None:

        def _default_executor(
            proto: ExperimentProtocol, spec: RunSpec, run_dir: Path, *, device: str,
            resume: bool, checkpoint_every: int, protocol_path: str | None,
        ) -> dict[str, Any]:
            if isolated:
                if not protocol_path:
                    raise ValueError("isolated 模式需要协议文件路径（protocol_path）")
                ctx = mp.get_context("spawn")
                proc = ctx.Process(
                    target=_child_entry,
                    args=(
                        str(protocol_path), spec.key(), device, str(run_dir), resume,
                        checkpoint_every, limits,
                    ),
                )
                proc.start()
                proc.join()
                if proc.exitcode != 0:
                    raise RuntimeError(f"run 子进程异常退出，exitcode={proc.exitcode}")
                return {}
            return execute_run(
                proto, spec, device=device, run_dir=run_dir, resume=resume,
                checkpoint_every=checkpoint_every, log=log, limits=limits,
            )

        run_executor: Executor = _default_executor
    else:
        run_executor = executor

    results: list[dict[str, Any]] = []
    failed: list[str] = []
    failed_lock = threading.Lock()

    def _run_one(spec: RunSpec) -> dict[str, Any] | None:
        run_dir = spec.run_dir(root)
        ok = False
        last_err = ""
        for attempt in range(max_retries + 1):
            try:
                run_executor(
                    protocol, spec, run_dir, device=device,
                    resume=resume or attempt > 0, checkpoint_every=checkpoint_every,
                    protocol_path=protocol_path,
                )
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if log is not None:
                    log(f"[retry] {spec.key()} attempt {attempt + 1}/{max_retries + 1} 失败: {last_err}")
            prog = ProgressRecord.load(run_dir / "progress.json")
            if prog is not None and prog.status == STATUS_DONE:
                ok = True
                break
            if not last_err:
                last_err = (
                    f"run 未达到 done 状态: {prog.status if prog is not None else 'missing progress.json'}"
                )
            if log is not None:
                log(f"[retry] {spec.key()} attempt {attempt + 1}/{max_retries + 1} 未完成: {last_err}")
        if not ok:
            _mark_abandoned(run_dir, spec, device, last_err, sha, log=log)
            with failed_lock:
                failed.append(spec.key())
            return None
        result = _load_run_result(run_dir, spec)
        if log is not None:
            ret = result["metrics"].get("episode_return", {}).get("mean", 0.0)
            comp = result["metrics"].get("task_completion_rate", {}).get("mean", 0.0)
            log(
                f"{spec.scenario:8s} {spec.method:6s} seed={spec.seed} "
                f"ret={ret:.2f} comp={comp:.2f} wall={result['wall_time']:.1f}s device={device}"
            )
        return result

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_one, spec) for spec in runs]
            for future in futures:
                result = future.result()
                if result is not None:
                    results.append(result)
    else:
        for spec in runs:
            result = _run_one(spec)
            if result is not None:
                results.append(result)

    if failed:
        raise RuntimeError(f"以下 run 未达到 done，拒绝汇总: {failed}")

    payload: dict[str, Any] = {
        "config": protocol.to_dict(),
        "protocol_sha256": sha,
        "shard": {"index": shard_index, "count": shard_count},
        "runs": results,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    overrides = {
        "device": device,
        "scenarios": scenarios or [],
        "methods": methods or [],
        "train_seeds": train_seeds or [],
        "max_runs": max_runs,
        "resume": resume,
    }
    meta = collect_protocol_meta(
        protocol,
        device=device,
        shard_index=shard_index,
        shard_count=shard_count,
        overrides=overrides,
    )
    write_run_meta(meta, meta_out)
    require_run_meta(meta_out)  # 汇总前自检：字段不全或写入失败即抛错
    return payload
