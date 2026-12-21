"""真实引擎确定性核验（train-009）。

检查三件事并产出 results/determinism.json：
1) 同 seed 两次 reset（含关闭后重建环境）的初始快照是否逐位一致；
2) 同 seed + 同策略（RuleBasedPolicy）两次独立运行的逐步快照与动作是否一致；
3) 用 Replayer 在真实引擎上重放同一动作序列，轨迹是否一致。

用法：
  uv run python scripts/check_determinism.py                       # 默认真实引擎 bluesky
  uv run python scripts/check_determinism.py --engine fake
  uv run python scripts/check_determinism.py --steps 20 --out results/determinism.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from bluesky_pettingzoo import __version__
from bluesky_pettingzoo.baselines.rule_based import RuleBasedPolicy
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.evaluation.run_meta import hardware_info
from bluesky_pettingzoo.recording.replay import Replayer

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("x", "y", "alt", "gs", "hdg", "vs", "target_hdg", "target_spd", "target_alt", "progress")


def _cfg(seed: int) -> dict[str, Any]:
    return {
        "scenario": {"name": "crossing", "n_aircraft": 2, "seed": seed},
        "termination": {"los_tolerance": 100.0},
    }


def _snapshot_arrays(snap: Any) -> dict[str, np.ndarray]:
    return {name: np.asarray(getattr(snap, name), dtype=np.float64).copy() for name in FIELDS}


def _max_diff(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float:
    diffs = [float(np.max(np.abs(a[k] - b[k]))) if a[k].size else 0.0 for k in a]
    return max(diffs) if diffs else 0.0


def _run_episode(engine: str, seed: int, steps: int) -> dict[str, Any]:
    env = BlueSkyParallelEnv(engine=engine, config=_cfg(seed))
    policy = RuleBasedPolicy()
    per_step: list[dict[str, np.ndarray]] = []
    actions_log: list[list[int]] = []
    returns: list[float] = []
    try:
        obs, infos = env.reset(seed=seed)
        per_step.append(_snapshot_arrays(env.last_snapshot()))
        for _ in range(steps):
            if not env.agents:
                break
            acting = list(env.agents)
            actions = {a: policy.act(obs[a], infos[a]["action_mask"]) for a in acting}
            actions_log.append([int(v) for a in acting for v in np.asarray(actions[a]).reshape(-1)])
            obs, rewards, term, trunc, infos = env.step(actions)
            per_step.append(_snapshot_arrays(env.last_snapshot()))
            returns.append(float(sum(rewards.values())))
        result = {
            "steps": len(actions_log),
            "sim_time": float(env.sim_time),
            "fingerprint": env.scenario_fingerprint,
            "per_step": per_step,
            "actions": actions_log,
            "returns": returns,
            "action_log": list(env._action_log),
            "scenario": env._scenario,
        }
    finally:
        env.close()
    return result


def check(engine: str, seed: int, steps: int) -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1) reset 确定性：同环境 reset 两次 + 关闭重建后 reset
    env = BlueSkyParallelEnv(engine=engine, config=_cfg(seed))
    try:
        env.reset(seed=seed)
        snap_a = _snapshot_arrays(env.last_snapshot())
        env.reset(seed=seed)
        snap_b = _snapshot_arrays(env.last_snapshot())
        reset_same_env_diff = _max_diff(snap_a, snap_b)
    finally:
        env.close()
    env = BlueSkyParallelEnv(engine=engine, config=_cfg(seed))
    try:
        env.reset(seed=seed)
        snap_c = _snapshot_arrays(env.last_snapshot())
    finally:
        env.close()
    reset_rebuilt_diff = _max_diff(snap_a, snap_c)

    # 2) 两次独立运行（新环境、同 seed、RuleBasedPolicy）
    run1 = _run_episode(engine, seed, steps)
    run2 = _run_episode(engine, seed, steps)
    n_common = min(len(run1["per_step"]), len(run2["per_step"]))
    two_run_max_diff = max(
        (_max_diff(run1["per_step"][i], run2["per_step"][i]) for i in range(n_common)),
        default=0.0,
    )
    actions_identical = run1["actions"] == run2["actions"]
    returns_max_diff = max(
        (abs(a - b) for a, b in zip(run1["returns"], run2["returns"], strict=False)), default=0.0
    )
    same_steps = run1["steps"] == run2["steps"]

    # 3) Replayer 重放（真实引擎）
    replay_diff = None
    replay_sim_time_diff = None
    if run1["scenario"] is not None:
        replayer = Replayer(config=_cfg(seed), engine=engine)
        record = replayer.replay(run1["scenario"], run1["action_log"])
        traj = record.metrics["trajectory"]
        n_cmp = min(len(traj["x"]), len(run1["per_step"]) - 1)
        if n_cmp > 0:
            xs = np.stack([s["x"] for s in run1["per_step"][1 : n_cmp + 1]])
            ys = np.stack([s["y"] for s in run1["per_step"][1 : n_cmp + 1]])
            replay_diff = float(
                max(np.max(np.abs(traj["x"][:n_cmp] - xs)), np.max(np.abs(traj["y"][:n_cmp] - ys)))
            )
        replay_sim_time_diff = abs(float(record.metrics["sim_time"]) - run1["sim_time"])

    deterministic = (
        reset_same_env_diff == 0.0
        and reset_rebuilt_diff == 0.0
        and two_run_max_diff == 0.0
        and actions_identical
        and same_steps
        and returns_max_diff == 0.0
        and (replay_diff is None or replay_diff == 0.0)
        and (replay_sim_time_diff is None or replay_sim_time_diff == 0.0)
    )
    return {
        "engine": engine,
        "scenario": "crossing",
        "n_aircraft": 2,
        "seed": seed,
        "requested_steps": steps,
        "reset_same_env_max_abs_diff": reset_same_env_diff,
        "reset_rebuilt_env_max_abs_diff": reset_rebuilt_diff,
        "two_run_max_abs_diff": two_run_max_diff,
        "two_run_actions_identical": actions_identical,
        "two_run_same_steps": same_steps,
        "two_run_returns_max_abs_diff": returns_max_diff,
        "run1_steps": run1["steps"],
        "replay_max_abs_diff_xy": replay_diff,
        "replay_sim_time_abs_diff": replay_sim_time_diff,
        "scenario_fingerprint": run1["fingerprint"],
        "deterministic": bool(deterministic),
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "env": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "bluesky_pettingzoo": __version__,
            "hardware": hardware_info("cpu"),
        },
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="真实引擎确定性核验（train-009）")
    parser.add_argument("--engine", default="bluesky", choices=("bluesky", "fake"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out", default=str(ROOT / "results" / "determinism.json"))
    args = parser.parse_args(argv)
    result = check(args.engine, args.seed, args.steps)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "env"}, ensure_ascii=False, indent=2))
    print(f"written to {out}")
    return result


if __name__ == "__main__":
    main()
