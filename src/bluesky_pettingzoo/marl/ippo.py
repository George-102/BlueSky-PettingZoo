"""IPPO：独立策略优化（局部观测价值头）。"""
from __future__ import annotations

from bluesky_pettingzoo.marl.ppo import PPOTrainer


class IPPOTrainer(PPOTrainer):
    critic_input = "local_obs"
