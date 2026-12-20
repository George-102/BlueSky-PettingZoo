"""MAPPO：集中训练分布执行（集中式 Critic 使用 env.state()）。"""
from __future__ import annotations

from bluesky_pettingzoo.marl.ppo import PPOTrainer


class MAPPOTrainer(PPOTrainer):
    critic_input = "global_state"
