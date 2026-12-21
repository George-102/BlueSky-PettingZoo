"""轨迹级多进程采样（train-004）。

与旧 ``ParallelRolloutSampler`` 不同：worker 回传完整 PPO 轨迹数组（含末尾 V(s_next)），
主进程合并后统一计算 GAE 并更新；worker 使用随机采样，不回传 episode 摘要。
"""
from __future__ import annotations

import multiprocessing as mp
import time
from typing import Any

import numpy as np
import torch

from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.marl.buffer import RolloutBuffer

CHUNK_FIELDS: tuple[str, ...] = (
    "obs_own",
    "obs_neighbors",
    "obs_neighbor_mask",
    "state",
    "actions",
    "logp",
    "values",
    "bootstrap_values",
    "rewards",
    "terminations",
    "truncations",
    "valid",
    "mask_hdg",
    "mask_spd",
    "mask_vs",
)


def _env_dict(config: Any) -> dict[str, Any]:
    if hasattr(config, "to_dict"):
        return dict(config.to_dict())
    return dict(config)


def build_task(trainer: Any, steps: int, seed: int) -> dict[str, Any]:
    """把主进程 trainer 的策略参数与配置打包为可 pickle 的 worker 任务。"""
    method = (
        "ippo"
        if trainer.critic_input == "local_obs"
        else ("mappo_norm" if trainer.critic_state_norm else "mappo")
    )
    actor_state = {k: v.detach().cpu() for k, v in trainer.actor.state_dict().items()}
    critic_state = (
        {k: v.detach().cpu() for k, v in trainer.critic.state_dict().items()}
        if trainer.critic is not None
        else None
    )
    state_rms_state = (
        trainer.state_rms.state_dict() if trainer.state_rms is not None else None
    )
    return {
        "config": _env_dict(trainer.env.config),
        "engine": getattr(trainer.env, "engine", "fake"),
        "seed": int(seed),
        "steps": int(steps),
        "n_agents": len(trainer.env.possible_agents),
        "k": int(trainer.k),
        "state_dim": int(trainer.state_dim),
        "hidden": list(getattr(trainer.actor, "hidden", [64, 64])),
        "method": method,
        "actor_state": actor_state,
        "critic_state": critic_state,
        "state_rms_state": state_rms_state,
        "trainer_kwargs": {
            "gamma": float(trainer.gamma),
            "lam": float(trainer.lam),
            "clip_eps": float(trainer.clip_eps),
            "lr": float(trainer.lr),
            "epochs": int(trainer.epochs),
            "c_v": float(trainer.c_v),
            "c_e": float(trainer.c_e),
            "max_grad_norm": float(trainer.max_grad_norm),
            "minibatch_size": int(trainer.minibatch_size),
            "reward_scale": float(trainer.reward_scale),
            "critic_state_norm": bool(trainer.critic_state_norm),
            "state_norm_epsilon": float(trainer.state_norm_epsilon),
            "state_norm_clip": float(trainer.state_norm_clip),
        },
    }


def _build_worker_trainer(task: dict[str, Any], env: BlueSkyParallelEnv) -> Any:
    from bluesky_pettingzoo.marl.ippo import IPPOTrainer
    from bluesky_pettingzoo.marl.mappo import MAPPOTrainer

    seed = int(task["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    kwargs = dict(task["trainer_kwargs"])
    trainer: Any
    if task["method"] == "ippo":
        trainer = IPPOTrainer(
            env=env,
            hidden=list(task["hidden"]),
            seed=seed,
            device="cpu",
            reward_scale=kwargs.pop("reward_scale"),
            **{
                k: v
                for k, v in kwargs.items()
                if k in ("gamma", "lam", "clip_eps", "lr", "epochs", "c_v", "c_e", "max_grad_norm", "minibatch_size")
            },
        )
    else:
        trainer = MAPPOTrainer(
            env=env,
            hidden=list(task["hidden"]),
            seed=seed,
            device="cpu",
            reward_scale=kwargs.pop("reward_scale"),
            critic_state_norm=(task["method"] == "mappo_norm"),
            state_norm_epsilon=float(task["trainer_kwargs"]["state_norm_epsilon"]),
            state_norm_clip=float(task["trainer_kwargs"]["state_norm_clip"]),
            **{
                k: v
                for k, v in kwargs.items()
                if k in ("gamma", "lam", "clip_eps", "lr", "epochs", "c_v", "c_e", "max_grad_norm", "minibatch_size")
            },
        )
    trainer.actor.load_state_dict(task["actor_state"])
    if trainer.critic is not None and task["critic_state"] is not None:
        trainer.critic.load_state_dict(task["critic_state"])
    if trainer.state_rms is not None and task["state_rms_state"] is not None:
        trainer.state_rms.load_state_dict(task["state_rms_state"])
    return trainer


def _collect_chunk(task: dict[str, Any]) -> dict[str, Any]:
    """worker 入口：构造独立环境与策略，回传完整轨迹数组。"""
    env = BlueSkyParallelEnv(config=task["config"], engine=task["engine"])
    t0 = time.perf_counter()
    try:
        trainer = _build_worker_trainer(task, env)
        buffer = trainer.collect(task["steps"], seed=task["seed"], update_state_rms=False)
        # chunk 之间是不同的环境 reset；末尾必须截断 GAE 反向传播，
        # 同时保留 bootstrap_values=V(s_next)，这样与单进程 chunk 的 GAE 等价。
        if buffer.ptr > 0:
            last = buffer.ptr - 1
            for agent_idx in range(buffer.n_agents):
                if buffer.valid[last, agent_idx] and not buffer.terminations[last, agent_idx]:
                    buffer.truncations[last, agent_idx] = True
        payload: dict[str, Any] = {
            "seed": int(task["seed"]),
            "steps": int(buffer.ptr),
            "pid": int(mp.current_process().pid or 0),
            "wall_time": time.perf_counter() - t0,
        }
        for name in CHUNK_FIELDS:
            payload[name] = getattr(buffer, name)[: buffer.ptr].copy()
        return payload
    finally:
        env.close()


def merge_chunks(
    chunks: list[dict[str, Any]], n_agents: int, k: int, state_dim: int
) -> RolloutBuffer:
    """把 worker 轨迹按任务顺序拼成一个 RolloutBuffer；GAE 留给主进程统一计算。"""
    total = sum(int(c["steps"]) for c in chunks)
    buffer = RolloutBuffer(total, n_agents=n_agents, k=k, state_dim=state_dim)
    for name in CHUNK_FIELDS:
        pieces = [np.asarray(c[name]) for c in chunks]
        target = getattr(buffer, name)
        if total:
            target[:total] = np.concatenate(pieces, axis=0)
    buffer.ptr = total
    return buffer


class TrajectorySampler:
    """轨迹级采样器：按 chunk 并行采样，主进程合并并统一更新。"""

    def __init__(
        self,
        *,
        config: dict[str, Any],
        engine: str,
        n_agents: int,
        k: int,
        state_dim: int,
        hidden: list[int],
        method: str,
        trainer_kwargs: dict[str, Any],
        n_workers: int = 1,
        max_retries: int = 1,
    ) -> None:
        if n_workers < 1:
            raise ValueError(f"n_workers 必须 >= 1，得到 {n_workers}")
        if max_retries < 0:
            raise ValueError(f"max_retries 必须 >= 0，得到 {max_retries}")
        self.config = config
        self.engine = engine
        self.n_agents = int(n_agents)
        self.k = int(k)
        self.state_dim = int(state_dim)
        self.hidden = list(hidden)
        self.method = method
        self.trainer_kwargs = dict(trainer_kwargs)
        self.n_workers = int(n_workers)
        self.max_retries = int(max_retries)
        self.last_stats: dict[str, Any] = {}

    @classmethod
    def from_trainer(
        cls, trainer: Any, *, n_workers: int = 1, max_retries: int = 1
    ) -> TrajectorySampler:
        method = (
            "ippo"
            if trainer.critic_input == "local_obs"
            else ("mappo_norm" if trainer.critic_state_norm else "mappo")
        )
        return cls(
            config=_env_dict(trainer.env.config),
            engine=getattr(trainer.env, "engine", "fake"),
            n_agents=len(trainer.env.possible_agents),
            k=int(trainer.k),
            state_dim=int(trainer.state_dim),
            hidden=list(getattr(trainer.actor, "hidden", [64, 64])),
            method=method,
            trainer_kwargs=build_task(trainer, 1, 0)["trainer_kwargs"],
            n_workers=n_workers,
            max_retries=max_retries,
        )

    def _run_with_retry(self, task: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for _attempt in range(self.max_retries + 1):
            try:
                return _collect_chunk(task)
            except Exception as exc:  # worker 异常退出时重试该分片
                last_error = exc
        assert last_error is not None
        raise last_error

    def _pool_result_with_retry(
        self,
        result: Any,
        task: dict[str, Any],
        ctx: Any,
        pool_holder: dict[str, Any],
        last_stats: dict[str, Any],
    ) -> dict[str, Any]:
        """取回一个 chunk；worker 异常退出（含进程池损坏）时重建 pool 并在上限内重试。"""
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return result.get()
            except Exception as exc:
                last_error = exc
                last_stats["worker_retries"] = int(last_stats.get("worker_retries", 0)) + 1
                if attempt >= self.max_retries:
                    break
                # worker 崩溃可能损坏整个进程池；重建后重新提交该分片
                try:
                    pool_holder["pool"].terminate()
                    pool_holder["pool"].join()
                except Exception:
                    pass
                pool_holder["pool"] = ctx.Pool(processes=self.n_workers)
                result = pool_holder["pool"].apply_async(_collect_chunk, (task,))
        assert last_error is not None
        last_stats["worker_exhausted"] = True
        raise last_error

    def collect(self, trainer: Any, steps: int, seed: int) -> RolloutBuffer:
        steps = int(steps)
        if steps < 1:
            raise ValueError(f"steps 必须为正整数，得到 {steps}")
        if self.n_workers > steps:
            raise ValueError(f"n_workers={self.n_workers} 不能大于 steps={steps}")
        base, remainder = divmod(steps, self.n_workers)
        sizes = [base + (1 if i < remainder else 0) for i in range(self.n_workers)]
        tasks = [build_task(trainer, size, seed + i) for i, size in enumerate(sizes)]

        t0 = time.perf_counter()
        retry_stats: dict[str, Any] = {}
        if self.n_workers == 1:
            chunks = [self._run_with_retry(tasks[0])]
        else:
            ctx = mp.get_context("spawn")
            pool_holder: dict[str, Any] = {"pool": ctx.Pool(processes=self.n_workers)}
            try:
                chunks = []
                for task in tasks:
                    async_result = pool_holder["pool"].apply_async(_collect_chunk, (task,))
                    chunks.append(
                        self._pool_result_with_retry(
                            async_result, task, ctx, pool_holder, retry_stats
                        )
                    )
            finally:
                pool_holder["pool"].terminate()
                pool_holder["pool"].join()
        wall = max(time.perf_counter() - t0, 1e-9)

        buffer = merge_chunks(chunks, self.n_agents, self.k, self.state_dim)
        if trainer.state_rms is not None:
            trainer.state_rms.update(buffer.state[: buffer.ptr].astype(np.float64))
        self.last_stats = {
            "n_workers": self.n_workers,
            "wall_time": wall,
            "steps_per_sec": float(sum(c["steps"] for c in chunks)) / wall,
            "chunks": len(chunks),
            "worker_retries": int(retry_stats.get("worker_retries", 0)),
        }
        return buffer
