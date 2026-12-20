"""基线策略测试。"""
from __future__ import annotations

import numpy as np

from bluesky_pettingzoo.baselines.random_policy import RandomPolicy
from bluesky_pettingzoo.baselines.rule_based import RuleBasedPolicy
from bluesky_pettingzoo.config.config import EnvConfig
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.evaluation.evaluator import Evaluator


def test_random_policy_respects_mask() -> None:
    pol = RandomPolicy(0)
    obs = {}
    mask = (
        np.array([1, 1, 0, 0, 0], dtype=np.int8),
        np.array([0, 1, 0], dtype=np.int8),
        np.array([0, 1, 1], dtype=np.int8),
    )
    for _ in range(20):
        act = pol.act(obs, mask)
        assert act[0] in (0, 1)
        assert act[1] == 1
        assert act[2] in (1, 2)


def test_rule_based_policy_zero_collision_on_crossing() -> None:
    cfg = EnvConfig.from_dict(
        {
            "scenario": {"name": "crossing", "n_aircraft": 4, "seed": 0},
            "termination": {"los_tolerance": 100.0},
        }
    )
    ev = Evaluator(config=cfg, engine="fake", seeds=[0, 1])
    records = ev.run(policy=RuleBasedPolicy())
    for rec in records:
        assert rec.metrics["collision_count"] == 0.0
        assert rec.metrics["task_completion_rate"] >= 0.5


def test_rule_based_actions_are_in_space_and_mask() -> None:
    env = BlueSkyParallelEnv(engine="fake", config={"scenario": {"name": "crossing", "n_aircraft": 4}})
    obs, infos = env.reset(seed=0)
    pol = RuleBasedPolicy()
    for aid in env.agents:
        act = pol.act(obs[aid], infos[aid]["action_mask"])
        assert env.action_space(aid).contains(act)
        mh, ms, mv = infos[aid]["action_mask"]
        assert mh[act[0]] == 1 and ms[act[1]] == 1 and mv[act[2]] == 1
    env.close()
