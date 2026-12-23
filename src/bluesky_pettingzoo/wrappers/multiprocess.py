"""多进程摘要采样（**仅评估/诊断用，不可用于 PPO 训练**）。

计划 §4.1 / D12 约束：本类 worker 以 `argmax` 执行动作且只回传 episode 摘要，
不满足 PPO 轨迹级随机采样与完整优势估计契约；训练轨迹采样请使用
`marl/trajectory_sampler.py::TrajectorySampler`（`sampler_workers > 1`）。
"""
from __future__ import annotations

import multiprocessing as mp
import time
from typing import Any

import numpy as np

from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv


def _worker_rollout(task: dict[str, Any]) -> dict[str, Any]:
    """子进程入口：构造独立环境，加载策略参数并跑一个 episode。"""
    import torch

    from bluesky_pettingzoo.marl.networks import ActorNetwork, encode_obs

    cfg = task["config"]
    engine = task["engine"]
    seed = int(task["seed"])
    max_steps = int(task["max_steps"])
    actor_state = task.get("actor_state")
    hidden = list(task.get("hidden", [128, 128]))
    k = int(task.get("k", 5))
    env = BlueSkyParallelEnv(config=cfg, engine=engine)
    actor = ActorNetwork(k=k, hidden=hidden, value_head=False)
    if actor_state is not None:
        actor.load_state_dict(actor_state)
    actor.eval()
    t0 = time.perf_counter()
    try:
        obs, infos = env.reset(seed=seed)
        total_return = 0.0
        steps = 0
        while env.agents and steps < max_steps:
            acting = list(env.agents)
            own = torch.as_tensor(
                np.stack([obs[a]["own"] for a in acting]).astype(np.float32)
            )
            nb = torch.as_tensor(
                np.stack([obs[a]["neighbors"] for a in acting]).astype(np.float32)
            )
            nm = torch.as_tensor(
                np.stack([obs[a]["neighbor_mask"] for a in acting]).astype(np.float32)
            )
            x = encode_obs(own, nb, nm)
            masks = tuple(
                torch.as_tensor(
                    np.stack([infos[a]["action_mask"][d] for a in acting]).astype(np.float32)
                )
                for d in range(3)
            )
            with torch.no_grad():
                logits, _ = actor(x, masks)
                acts = torch.stack([torch.argmax(lg, dim=-1) for lg in logits], dim=-1).numpy()
            actions = {a: acts[i] for i, a in enumerate(acting)}
            obs, rewards, term, trunc, infos = env.step(actions)
            total_return += float(sum(rewards.values()))
            steps += 1
        return {
            "seed": seed,
            "pid": int(mp.current_process().pid or 0),
            "steps": steps,
            "episode_return": total_return,
            "sim_time": float(env.sim_time),
            "wall_time": time.perf_counter() - t0,
        }
    finally:
        env.close()


class ParallelRolloutSampler:
    """基于 spawn 的多进程采样器；worker 数 = 并行进程数（每进程一个引擎实例）。"""

    def __init__(
        self,
        config: dict[str, Any] | Any,
        n_workers: int = 2,
        engine: str = "fake",
        k: int = 5,
        hidden: list[int] | None = None,
    ) -> None:
        self.config = config.to_dict() if hasattr(config, "to_dict") else config
        self.n_workers = int(n_workers)
        self.engine = engine
        self.k = int(k)
        self.hidden = list(hidden or [128, 128])
        self._ctx = mp.get_context("spawn")

    def collect(
        self,
        seeds: list[int],
        max_steps: int = 100,
        actor_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tasks = [
            {
                "config": self.config,
                "engine": self.engine,
                "seed": int(seed),
                "max_steps": int(max_steps),
                "actor_state": actor_state,
                "k": self.k,
                "hidden": self.hidden,
            }
            for seed in seeds
        ]
        wall0 = time.perf_counter()
        with self._ctx.Pool(processes=self.n_workers) as pool:
            results = pool.map(_worker_rollout, tasks)
        wall = time.perf_counter() - wall0
        total_steps = sum(r["steps"] for r in results)
        return {
            "results": results,
            "wall_time": wall,
            "total_steps": total_steps,
            "steps_per_sec": total_steps / max(wall, 1e-9),
            "n_workers": self.n_workers,
        }

    def collect_with_actor(
        self,
        actor: Any,
        seeds: list[int],
        max_steps: int = 100,
    ) -> dict[str, Any]:
        """同步主进程策略参数到各 worker 并回收轨迹。"""
        state = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
        return self.collect(seeds=seeds, max_steps=max_steps, actor_state=state)
