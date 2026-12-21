"""PPOTrainer：采集、更新、评估与 checkpoint（IPPO / MAPPO 基类）。"""
from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.evaluation.evaluator import Evaluator
from bluesky_pettingzoo.marl.buffer import RolloutBuffer
from bluesky_pettingzoo.marl.guards import (
    assert_bounded,
    assert_finite,
    buffer_guard_stats,
    checked_float,
    gradient_guard,
)
from bluesky_pettingzoo.marl.networks import ActorNetwork, encode_obs
from bluesky_pettingzoo.marl.norm import RunningMeanStd


class PPOTrainer:
    critic_input = "local_obs"

    def __init__(
        self,
        env: BlueSkyParallelEnv,
        hidden: list[int] | None = None,
        gamma: float = 0.99,
        lam: float = 0.95,
        clip_eps: float = 0.2,
        lr: float = 3e-4,
        epochs: int = 4,
        c_v: float = 0.5,
        c_e: float = 0.01,
        max_grad_norm: float = 0.5,
        minibatch_size: int = 256,
        seed: int = 0,
        device: str = "cpu",
        reward_scale: float = 0.02,
        critic_state_norm: bool = False,
        state_norm_epsilon: float = 1e-4,
        state_norm_clip: float = 10.0,
    ) -> None:
        torch.manual_seed(seed)
        self.env = env
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.clip_eps = float(clip_eps)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.c_v = float(c_v)
        self.c_e = float(c_e)
        self.max_grad_norm = float(max_grad_norm)
        self.minibatch_size = int(minibatch_size)
        self.reward_scale = float(reward_scale)
        self.device = torch.device(device)
        from typing import cast

        from gymnasium import spaces

        obs_space = cast(spaces.Dict, env.observation_spaces[env.possible_agents[0]])
        mask_shape = obs_space["neighbor_mask"].shape
        assert mask_shape is not None
        self.k = int(mask_shape[0])
        self.state_dim = (
            int(env.state().shape[0])
            if env._snap is not None
            else 1 + 13 * len(env.possible_agents)
        )
        self.actor = ActorNetwork(
            k=self.k, hidden=hidden, value_head=(self.critic_input == "local_obs")
        ).to(self.device)
        self.critic = (
            None
            if self.critic_input == "local_obs"
            else self._build_critic(hidden).to(self.device)
        )
        params = list(self.actor.parameters()) + (list(self.critic.parameters()) if self.critic else [])
        self.optimizer = torch.optim.Adam(params, lr=self.lr)
        self.critic_state_norm = bool(critic_state_norm)
        self.state_norm_epsilon = float(state_norm_epsilon)
        self.state_norm_clip = float(state_norm_clip)
        self.state_rms: RunningMeanStd | None = (
            RunningMeanStd(
                (self.state_dim,), epsilon=self.state_norm_epsilon, clip=self.state_norm_clip
            )
            if self.critic is not None and self.critic_state_norm
            else None
        )

    def _build_critic(self, hidden: list[int] | None) -> nn.Module:
        from bluesky_pettingzoo.marl.networks import CentralizedCritic

        return CentralizedCritic(self.state_dim, hidden=hidden)

    def _critic_state_tensor(self, state: np.ndarray | torch.Tensor) -> torch.Tensor:
        """把全局状态转为 Critic 输入；启用归一化时使用冻结统计量。"""
        if isinstance(state, torch.Tensor):
            arr = state.detach().cpu().numpy().astype(np.float64)
        else:
            arr = np.asarray(state, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if self.state_rms is not None:
            arr = self.state_rms.normalize(arr)
        return torch.as_tensor(arr, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------------ 动作选择
    def _tensors_from_obs(
        self, obs: dict[str, dict[str, np.ndarray]], agent_ids: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        own = np.stack([obs[a]["own"] for a in agent_ids]).astype(np.float32)
        nb = np.stack([obs[a]["neighbors"] for a in agent_ids]).astype(np.float32)
        nm = np.stack([obs[a]["neighbor_mask"] for a in agent_ids]).astype(np.float32)
        return (
            torch.as_tensor(own, device=self.device),
            torch.as_tensor(nb, device=self.device),
            torch.as_tensor(nm, device=self.device),
        )

    @torch.no_grad()
    def select_actions(
        self,
        obs: dict[str, dict[str, np.ndarray]],
        masks: dict[str, tuple[np.ndarray, ...]],
        agent_ids: list[str],
        state: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        own, nb, nm = self._tensors_from_obs(obs, agent_ids)
        x = encode_obs(own, nb, nm)
        mask_t = tuple(
            torch.as_tensor(
                np.stack([masks[a][d] for a in agent_ids]).astype(np.float32),
                device=self.device,
            )
            for d in range(3)
        )
        logits, value = self.actor(x, mask_t)
        actions = []
        logps = []
        for _d, lg in enumerate(logits):
            if deterministic:
                act = torch.argmax(lg, dim=-1)
            else:
                act = torch.distributions.Categorical(logits=lg).sample()
            actions.append(act)
            logps.append(torch.log_softmax(lg, dim=-1).gather(-1, act.unsqueeze(-1)).squeeze(-1))
        act_arr = torch.stack(actions, dim=-1).cpu().numpy().astype(np.int64)
        logp_arr = torch.stack(logps, dim=-1).sum(dim=-1).cpu().numpy().astype(np.float32)
        if self.critic is not None:
            st = self._critic_state_tensor(state)
            v = self.critic(st).expand(len(agent_ids))
        else:
            assert value is not None
            v = value
        return act_arr, logp_arr, v.cpu().numpy().astype(np.float32)

    def _value_of(
        self,
        obs: dict[str, dict[str, np.ndarray]],
        agent_ids: list[str],
        state: np.ndarray,
    ) -> np.ndarray:
        if not agent_ids:
            return np.zeros(0, dtype=np.float32)
        with torch.no_grad():
            if self.critic is not None:
                st = self._critic_state_tensor(state)
                return self.critic(st).expand(len(agent_ids)).cpu().numpy().astype(np.float32)
            own, nb, nm = self._tensors_from_obs(obs, agent_ids)
            x = encode_obs(own, nb, nm)
            zeros = tuple(
                torch.ones((len(agent_ids), n), device=self.device) for n in (5, 3, 3)
            )
            _, v = self.actor(x, zeros)
            assert v is not None
            return v.cpu().numpy().astype(np.float32)

    def act(self, obs: dict[str, np.ndarray], action_mask: tuple[np.ndarray, ...]) -> np.ndarray:
        """单 Agent 确定性策略（供 Evaluator 使用）。"""
        own = torch.as_tensor(obs["own"][None, :].astype(np.float32), device=self.device)
        nb = torch.as_tensor(obs["neighbors"][None, :, :].astype(np.float32), device=self.device)
        nm = torch.as_tensor(obs["neighbor_mask"][None, :].astype(np.float32), device=self.device)
        x = encode_obs(own, nb, nm)
        mask_t = tuple(
            torch.as_tensor(np.asarray(m)[None, :].astype(np.float32), device=self.device)
            for m in action_mask
        )
        with torch.no_grad():
            logits, _ = self.actor(x, mask_t)
            return np.array([int(torch.argmax(lg, dim=-1)[0]) for lg in logits], dtype=np.int64)

    # ------------------------------------------------------------------ 采集
    def collect(
        self, steps: int, seed: int | None = None, *, update_state_rms: bool = True
    ) -> RolloutBuffer:
        env = self.env
        n_agents = len(env.possible_agents)
        buf = RolloutBuffer(
            capacity=steps, n_agents=n_agents, k=self.k, state_dim=self.state_dim
        )
        obs, infos = env.reset(seed=seed)
        cur_seed = seed
        for _t in range(steps):
            acting = list(env.agents)
            if not acting:
                cur_seed = (cur_seed or 0) + 1
                obs, infos = env.reset(seed=cur_seed)
                acting = list(env.agents)
            masks = {a: infos[a]["action_mask"] for a in acting}
            state = env.state()
            # 训练期在线更新；评估/推理路径（act/select_actions）只读取冻结统计量
            if self.state_rms is not None and update_state_rms:
                self.state_rms.update(np.asarray(state, dtype=np.float64)[None, :])
            actions, logp, values = self.select_actions(obs, masks, acting, state)
            act_dict = {a: actions[i] for i, a in enumerate(acting)}
            obs_next, rewards, terminations, truncations, infos_next = env.step(act_dict)
            state_next = env.state()
            # 组装槽位数组
            own = np.zeros((n_agents, 13), dtype=np.float32)
            nb = np.zeros((n_agents, self.k, 11), dtype=np.float32)
            nm = np.zeros((n_agents, self.k), dtype=np.int8)
            act_arr = np.zeros((n_agents, 3), dtype=np.int64)
            logp_arr = np.zeros(n_agents, dtype=np.float32)
            val_arr = np.zeros(n_agents, dtype=np.float32)
            boot_arr = np.zeros(n_agents, dtype=np.float32)
            rew_arr = np.zeros(n_agents, dtype=np.float32)
            term_arr = np.zeros(n_agents, dtype=bool)
            trunc_arr = np.zeros(n_agents, dtype=bool)
            valid_arr = np.zeros(n_agents, dtype=bool)
            mh_arr = np.zeros((n_agents, 5), dtype=np.int8)
            ms_arr = np.zeros((n_agents, 3), dtype=np.int8)
            mv_arr = np.zeros((n_agents, 3), dtype=np.int8)
            # 下一步价值（用于 bootstrap）：仍活动/被截断的 Agent 使用下一观测
            next_acting = [a for a in acting if a in obs_next]
            next_vals = self._value_of(obs_next, next_acting, state_next) if next_acting else np.zeros(0)
            next_v_map = {a: float(v) for a, v in zip(next_acting, next_vals, strict=False)}
            for i, a in enumerate(acting):
                slot = env.possible_agents.index(a)
                own[slot] = obs[a]["own"]
                nb[slot] = obs[a]["neighbors"]
                nm[slot] = obs[a]["neighbor_mask"]
                act_arr[slot] = actions[i]
                logp_arr[slot] = logp[i]
                val_arr[slot] = values[i]
                rew_arr[slot] = float(rewards.get(a, 0.0)) * self.reward_scale
                term_arr[slot] = bool(terminations.get(a, False))
                trunc_arr[slot] = bool(truncations.get(a, False))
                valid_arr[slot] = True
                mh, ms, mv = masks[a]
                mh_arr[slot] = mh
                ms_arr[slot] = ms
                mv_arr[slot] = mv
                if term_arr[slot]:
                    boot_arr[slot] = 0.0
                else:
                    boot_arr[slot] = next_v_map.get(a, 0.0)
            buf.add(
                own, nb, nm, state, act_arr, logp_arr, val_arr, boot_arr,
                rew_arr, term_arr, trunc_arr, valid_arr,
                mh_arr, ms_arr, mv_arr,
            )
            obs, infos = obs_next, infos_next
        return buf

    def collect_parallel(
        self, steps: int, seed: int | None = None, *, n_workers: int = 1
    ) -> RolloutBuffer:
        """轨迹级多进程采集；worker 回传完整轨迹，主进程合并后统一 GAE。"""
        from bluesky_pettingzoo.marl.trajectory_sampler import TrajectorySampler

        sampler = TrajectorySampler.from_trainer(self, n_workers=n_workers)
        buffer = sampler.collect(self, steps, int(seed or 0))
        self.last_sampler_stats = dict(sampler.last_stats)
        return buffer

    # ------------------------------------------------------------------ 更新
    def update(self, buffer: RolloutBuffer, epochs: int | None = None) -> dict[str, float]:
        epochs = self.epochs if epochs is None else int(epochs)
        buffer.compute_gae(self.gamma, self.lam)
        stats: dict[str, float] = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "total_loss": 0.0,
            "grad_norm_before": 0.0,
            "grad_norm_after": 0.0,
            "updates": 0,
        }
        valid = np.asarray(buffer.valid[: buffer.ptr], dtype=bool)
        for name in ("advantages", "returns", "values", "logp"):
            arr = getattr(buffer, name)[: buffer.ptr][valid]
            assert_finite(name, arr)
            assert_bounded(name, arr)
        stats.update(buffer_guard_stats(buffer, self.reward_scale))

        params = list(self.actor.parameters()) + (
            list(self.critic.parameters()) if self.critic is not None else []
        )
        for _ in range(epochs):
            for batch in buffer.minibatches(self.minibatch_size):
                own = batch["obs_own"].to(self.device)
                nb = batch["obs_neighbors"].to(self.device)
                nm = batch["obs_neighbor_mask"].to(self.device)
                x = encode_obs(own, nb, nm)
                mask_t = (
                    batch["mask_hdg"].to(self.device),
                    batch["mask_spd"].to(self.device),
                    batch["mask_vs"].to(self.device),
                )
                logits, value = self.actor(x, mask_t)
                bs = x.shape[0]
                actions = batch["actions"].to(self.device)
                logp_new = torch.zeros(bs, device=self.device)
                entropy_t = torch.zeros(bs, device=self.device)
                for d, lg in enumerate(logits):
                    dist = torch.distributions.Categorical(logits=lg)
                    logp_new = logp_new + dist.log_prob(actions[:, d])
                    entropy_t = entropy_t + dist.entropy()
                assert_finite("logp_new", logp_new)
                assert_bounded("logp_new", logp_new)
                assert_finite("entropy", entropy_t)
                assert_bounded("entropy", entropy_t)

                logp_old = batch["logp_old"].to(self.device)
                assert_finite("logp_old", logp_old)
                assert_bounded("logp_old", logp_old)
                adv = batch["advantages"].to(self.device)
                assert_finite("advantages", adv)
                assert_bounded("advantages", adv)
                returns = batch["returns"].to(self.device)
                assert_finite("returns", returns)
                assert_bounded("returns", returns)
                std = adv.std(unbiased=False)
                adv = (adv - adv.mean()) / (std + 1e-8)
                assert_finite("advantages_normalized", adv)
                assert_bounded("advantages_normalized", adv)

                ratio = torch.exp(logp_new - logp_old)
                assert_finite("ratio", ratio)
                assert_bounded("ratio", ratio)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
                policy_loss = -torch.min(surr1, surr2).mean()
                if self.critic is not None:
                    v = self.critic(self._critic_state_tensor(batch["state"]))
                else:
                    assert value is not None
                    v = value
                assert_finite("value", v)
                assert_bounded("value", v)
                value_loss = ((v - returns) ** 2).mean()
                ent = entropy_t.mean()
                loss = policy_loss + self.c_v * value_loss - self.c_e * ent
                policy_loss_v = checked_float("policy_loss", policy_loss)
                value_loss_v = checked_float("value_loss", value_loss)
                entropy_v = checked_float("entropy", ent)
                total_loss_v = checked_float("total_loss", loss)

                self.optimizer.zero_grad()
                loss.backward()
                grad_before, grad_after = gradient_guard(params, self.max_grad_norm)
                self.optimizer.step()
                stats["policy_loss"] += policy_loss_v
                stats["value_loss"] += value_loss_v
                stats["entropy"] += entropy_v
                stats["total_loss"] += total_loss_v
                stats["grad_norm_before"] += grad_before
                stats["grad_norm_after"] += grad_after
                stats["updates"] += 1
        for key in ("policy_loss", "value_loss", "entropy", "total_loss", "grad_norm_before", "grad_norm_after"):
            if stats["updates"]:
                stats[key] /= stats["updates"]
        return stats

    # ------------------------------------------------------------------ 评估与保存
    def evaluate(
        self,
        env: BlueSkyParallelEnv | None = None,
        seeds: list[int] | None = None,
        engine: str = "fake",
    ) -> dict[str, Any]:
        env = env or self.env
        ev = Evaluator(config=env.config, engine=engine, seeds=seeds or [0, 1, 2])
        records = ev.run(env=env, policy=self)
        agg = ev.aggregate(records)
        return {
            "mean_episode_return": agg.get("episode_return", {}).get("mean", 0.0),
            "mean_completion_rate": agg.get("task_completion_rate", {}).get("mean", 0.0),
            "mean_collisions": agg.get("collision_count", {}).get("mean", 0.0),
            "records": records,
            "aggregate": agg,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict() if self.critic is not None else None,
            "optimizer": self.optimizer.state_dict(),
            "state_rms": self.state_rms.state_dict() if self.state_rms is not None else None,
            "config": {
                "critic_input": self.critic_input,
                "k": self.k,
                "state_dim": self.state_dim,
                "gamma": self.gamma,
                "lam": self.lam,
                "clip_eps": self.clip_eps,
                "lr": self.lr,
                "epochs": self.epochs,
                "c_v": self.c_v,
                "c_e": self.c_e,
                "max_grad_norm": self.max_grad_norm,
                "minibatch_size": self.minibatch_size,
                "reward_scale": self.reward_scale,
                "critic_state_norm": self.critic_state_norm,
                "state_norm_epsilon": self.state_norm_epsilon,
                "state_norm_clip": self.state_norm_clip,
            },
        }
        torch.save(payload, path)

    def load(self, path: str | Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(payload["actor"])
        if self.critic is not None and payload.get("critic") is not None:
            self.critic.load_state_dict(payload["critic"])
        self.optimizer.load_state_dict(payload["optimizer"])
        saved_rms = payload.get("state_rms")
        if self.state_rms is not None and saved_rms is not None:
            self.state_rms.load_state_dict(saved_rms)


def run_training(
    trainer: PPOTrainer,
    total_steps: int,
    rollout_steps: int = 256,
    seed: int = 0,
    log_every: int = 0,
    *,
    start_done_steps: int = 0,
    history: list[dict[str, float]] | None = None,
    on_rollout: Callable[[int, int, list[dict[str, float]]], None] | None = None,
    sampler_workers: int = 1,
) -> dict[str, Any]:
    """轻量训练循环：采集 -> 更新，返回历史指标。

    断点续训：``start_done_steps`` 为已完成的 env steps（必须为 ``rollout_steps`` 的整数倍，
    除非已到 total_steps），rollout 序号由其推导，保证续训的场景种子序列与不中断运行一致；
    ``history`` 传入已有历史则在其后追加；``on_rollout(rollout_idx, done_steps, history)``
    在每个 rollout 结束后回调（用于原子写 progress 与 checkpoint）。
    """
    if start_done_steps < 0 or start_done_steps > total_steps:
        raise ValueError(f"start_done_steps 越界: {start_done_steps} / {total_steps}")
    if 0 < start_done_steps < total_steps and start_done_steps % rollout_steps != 0:
        raise ValueError(
            f"start_done_steps={start_done_steps} 必须为 rollout_steps={rollout_steps} 的整数倍"
        )
    hist: list[dict[str, float]] = [] if history is None else history
    done = int(start_done_steps)
    start = time.perf_counter()
    rollout_idx = done // rollout_steps
    while done < total_steps:
        n = min(rollout_steps, total_steps - done)
        # 每次 rollout 切换场景种子，避免过拟合到单一几何构型
        if sampler_workers > 1:
            buf = trainer.collect_parallel(
                n, seed=seed + rollout_idx, n_workers=sampler_workers
            )
        else:
            buf = trainer.collect(n, seed=seed + rollout_idx)
        rollout_idx += 1
        stats = trainer.update(buf)
        if sampler_workers > 1:
            sample_stats = getattr(trainer, "last_sampler_stats", {})
            stats["sampler_steps_per_sec"] = float(sample_stats.get("steps_per_sec", 0.0))
            stats["sampler_wall_time"] = float(sample_stats.get("wall_time", 0.0))
        done += n
        stats["steps"] = float(done)
        hist.append(stats)
        if log_every and len(hist) % log_every == 0:
            print(f"[train] steps={done} total_loss={stats['total_loss']:.4f}")
        if on_rollout is not None:
            on_rollout(rollout_idx, done, hist)
    return {"history": hist, "steps": done, "wall_time": time.perf_counter() - start}
