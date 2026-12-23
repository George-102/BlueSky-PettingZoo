"""抽查 Tier B checkpoint：确定性策略直接运行 vs Replayer 动作序列重放。

用法：
  uv run python scripts/check_tier_b_replay.py \
    --protocol experiments/protocols/e4_real.yaml \
    --runs dense/mappo/seed2,merging/mappo/seed0

每个 run 使用固定评估种子，加载最终 checkpoint 后执行确定性策略并记录动作；
随后用同一场景与动作序列重建 episode，比较 x/y 轨迹、仿真时间与总回报。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.experiment.run_store import load_checkpoint
from bluesky_pettingzoo.experiment.runner import build_trainer, run_config
from bluesky_pettingzoo.recording.replay import Replayer

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("x", "y", "alt", "gs", "hdg", "vs", "target_hdg", "target_spd", "target_alt", "progress")


def _snapshot_arrays(snap: Any) -> dict[str, np.ndarray]:
    return {name: np.asarray(getattr(snap, name), dtype=np.float64).copy() for name in FIELDS}


def _max_diff(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float:
    diffs = [float(np.max(np.abs(a[k] - b[k]))) if a[k].size else 0.0 for k in a]
    return max(diffs) if diffs else 0.0


def check_run(
    protocol: Any,
    spec: Any,
    run_dir: str | Path,
    *,
    eval_seed: int,
) -> dict[str, Any]:
    """加载一个正式 run 的 checkpoint，比较直接确定性运行与 Replayer 重放。"""
    run_dir = Path(run_dir)
    checkpoint = run_dir / "checkpoint.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint 缺失: {checkpoint}")

    cfg = run_config(protocol, spec)
    env = BlueSkyParallelEnv(engine=protocol.engine, config=cfg)
    try:
        trainer = build_trainer(spec.method, protocol, env, spec.device, spec.seed)
        load_checkpoint(trainer, checkpoint)
        obs, infos = env.reset(seed=eval_seed)
        per_step: list[dict[str, np.ndarray]] = [_snapshot_arrays(env.last_snapshot())]
        total_return = 0.0
        while env.agents:
            actions = {
                aid: trainer.act(obs[aid], infos[aid]["action_mask"])
                for aid in env.agents
            }
            obs, rewards, _terminations, _truncations, infos = env.step(actions)
            total_return += float(sum(rewards.values()))
            per_step.append(_snapshot_arrays(env.last_snapshot()))
        scenario = env._scenario
        action_log = list(env._action_log)
        direct_steps = int(env.step_count)
        direct_sim_time = float(env.sim_time)
        fingerprint = env.scenario_fingerprint
    finally:
        env.close()

    if scenario is None:
        raise ValueError("无法取得正式 run 的场景实例")
    replayed = Replayer(config=cfg, engine=protocol.engine).replay(scenario, action_log)
    trajectory = replayed.metrics["trajectory"]
    n_cmp = min(len(trajectory["x"]), len(per_step) - 1)
    max_n = max((len(s["x"]) for s in per_step[1:]), default=0)
    direct_x = np.full((n_cmp, max_n), np.nan, dtype=np.float64)
    direct_y = np.full((n_cmp, max_n), np.nan, dtype=np.float64)
    for i, snap in enumerate(per_step[1 : n_cmp + 1]):
        direct_x[i, : len(snap["x"])] = snap["x"]
        direct_y[i, : len(snap["y"])] = snap["y"]
    if n_cmp > 0:
        replay_x = trajectory["x"][:n_cmp]
        replay_y = trajectory["y"][:n_cmp]
        valid = ~np.isnan(direct_x)
        replay_diff = float(
            max(
                np.max(np.abs(replay_x[valid] - direct_x[valid])),
                np.max(np.abs(replay_y[valid] - direct_y[valid])),
            )
        )
    else:
        replay_diff = 0.0
    sim_time_diff = abs(float(replayed.metrics["sim_time"]) - direct_sim_time)
    replay_return = float(sum(replayed.metrics.get("returns", {}).values()))
    return_diff = abs(replay_return - total_return)
    deterministic = (
        replay_diff == 0.0
        and sim_time_diff == 0.0
        and return_diff <= 1e-9
        and int(replayed.steps) == direct_steps
    )
    return {
        "run_key": spec.key(),
        "eval_seed": int(eval_seed),
        "checkpoint": str(checkpoint),
        "scenario_fingerprint": fingerprint,
        "steps": direct_steps,
        "direct_sim_time": direct_sim_time,
        "replay_sim_time": float(replayed.metrics["sim_time"]),
        "direct_return": total_return,
        "replay_return": replay_return,
        "replay_max_abs_diff_xy": replay_diff,
        "replay_sim_time_abs_diff": sim_time_diff,
        "replay_return_abs_diff": return_diff,
        "deterministic": bool(deterministic),
    }


def _parse_runs(values: list[str]) -> list[tuple[str, str, int]]:
    runs: list[tuple[str, str, int]] = []
    for value in values:
        scenario, method, seed_text = value.split("/")
        if not seed_text.startswith("seed"):
            raise ValueError(f"run 格式应为 scenario/method/seedN，得到 {value!r}")
        runs.append((scenario, method, int(seed_text[4:])))
    return runs


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Tier B checkpoint Replayer 抽查")
    parser.add_argument("--protocol", default="experiments/protocols/e4_real.yaml")
    parser.add_argument("--run-root", default="results")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=["dense/mappo/seed2", "merging/mappo/seed0"],
        help="要抽查的 run，格式 scenario/method/seedN",
    )
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--out", default="results/tier_b_replay.json")
    args = parser.parse_args(argv)

    from bluesky_pettingzoo.config.protocol import load_protocol

    protocol = load_protocol(Path(args.protocol))
    specs = {spec.key(): spec for spec in protocol.expand_runs()}
    rows: list[dict[str, Any]] = []
    for scenario, method, seed in _parse_runs(args.runs):
        key = f"{protocol.name}/{scenario}/{method}/seed{seed}"
        spec = specs[key]
        run_dir = Path(args.run_root) / "runs" / Path(key)
        rows.append(check_run(protocol, spec, run_dir, eval_seed=args.eval_seed))

    result = {
        "protocol": str(args.protocol),
        "protocol_sha256": protocol.sha256(),
        "engine": protocol.engine,
        "eval_seed": args.eval_seed,
        "runs": rows,
        "all_deterministic": all(row["deterministic"] for row in rows),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"written to {out}")
    if not result["all_deterministic"]:
        raise SystemExit(1)
    return result


if __name__ == "__main__":
    main()
