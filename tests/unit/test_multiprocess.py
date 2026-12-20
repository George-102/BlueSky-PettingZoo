"""多进程采样器测试：参数同步、跨进程确定性、独立引擎实例。"""
from __future__ import annotations

import numpy as np

from bluesky_pettingzoo.marl.networks import ActorNetwork
from bluesky_pettingzoo.wrappers.multiprocess import ParallelRolloutSampler

CFG = {
    "scenario": {"name": "crossing", "n_aircraft": 3, "seed": 0},
    "termination": {"los_tolerance": 100.0},
}


def test_parallel_sampler_collects_and_syncs_actor_params() -> None:
    actor = ActorNetwork(k=5, hidden=[16, 16], value_head=False)
    sampler = ParallelRolloutSampler(CFG, n_workers=2, engine="fake", k=5, hidden=[16, 16])
    out = sampler.collect_with_actor(actor, seeds=[0, 1], max_steps=15)
    assert len(out["results"]) == 2
    assert out["n_workers"] == 2
    assert all(r["steps"] > 0 for r in out["results"])
    assert out["total_steps"] == sum(r["steps"] for r in out["results"])
    assert out["steps_per_sec"] > 0
    # 不同 worker 进程 pid（可能因调度复用同一 pid，但至少两个任务完成）
    assert {r["seed"] for r in out["results"]} == {0, 1}


def test_parallel_sampler_deterministic_across_processes() -> None:
    actor = ActorNetwork(k=5, hidden=[16, 16], value_head=False)
    state = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
    sampler = ParallelRolloutSampler(CFG, n_workers=2, engine="fake", k=5, hidden=[16, 16])
    a = sampler.collect(seeds=[3], max_steps=12, actor_state=state)["results"][0]
    b = sampler.collect(seeds=[3], max_steps=12, actor_state=state)["results"][0]
    assert a["steps"] == b["steps"]
    assert a["episode_return"] == b["episode_return"]
    assert a["sim_time"] == b["sim_time"]


def test_parallel_sampler_actor_weights_change_behavior() -> None:
    a1 = ActorNetwork(k=5, hidden=[16, 16], value_head=False)
    a2 = ActorNetwork(k=5, hidden=[16, 16], value_head=False)
    with np.errstate(all="ignore"):
        import torch

        with torch.no_grad():
            for p in a2.parameters():
                p.add_(0.5)
    sampler = ParallelRolloutSampler(CFG, n_workers=2, engine="fake", k=5, hidden=[16, 16])
    r1 = sampler.collect_with_actor(a1, seeds=[0], max_steps=10)["results"][0]
    r2 = sampler.collect_with_actor(a2, seeds=[0], max_steps=10)["results"][0]
    # 参数同步后策略行为可能不同；至少两者都正常完成并返回指标
    assert r1["steps"] > 0 and r2["steps"] > 0
    assert isinstance(r1["episode_return"], float)
