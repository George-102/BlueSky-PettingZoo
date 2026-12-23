"""记录、重放、安全监控、导出与评估测试。"""
from __future__ import annotations

import json

import numpy as np

from bluesky_pettingzoo.baselines.random_policy import RandomPolicy
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.evaluation.evaluator import Evaluator
from bluesky_pettingzoo.evaluation.exporter import Exporter
from bluesky_pettingzoo.evaluation.metrics import MetricsAggregator
from bluesky_pettingzoo.evaluation.safety import SafetyMonitor
from bluesky_pettingzoo.recording.recorder import Recorder
from bluesky_pettingzoo.recording.replay import Replayer

HOLD = np.array([2, 1, 1], dtype=np.int64)


def _cfg() -> dict:
    return {
        "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
        "termination": {"los_tolerance": 1000.0},
    }


def test_recorder_writes_files(tmp_path) -> None:
    rec = Recorder(enabled=True, out_dir=tmp_path, prefix="ep")
    env = BlueSkyParallelEnv(engine="fake", config=_cfg(), recorder=rec)
    env.reset(seed=0)
    while env.agents:
        env.step({a: HOLD.copy() for a in env.agents})
    files = sorted(p.name for p in tmp_path.iterdir())
    assert any(f.endswith("_events.json") for f in files)
    assert any(f.endswith("_trajectory.npz") for f in files)
    assert any(f.endswith("_record.json") for f in files)
    traj = np.load(tmp_path / "ep_0001_trajectory.npz")
    for key in ("t", "x", "y", "alt", "hdg", "gs", "vs"):
        assert key in traj
    payload = json.loads((tmp_path / "ep_0001_record.json").read_text(encoding="utf-8"))
    assert payload["steps"] > 0
    env.close()


def test_recorder_disabled_writes_nothing(tmp_path) -> None:
    rec = Recorder(enabled=False, out_dir=tmp_path)
    env = BlueSkyParallelEnv(engine="fake", config=_cfg(), recorder=rec)
    env.reset(seed=0)
    while env.agents:
        env.step({a: HOLD.copy() for a in env.agents})
    assert list(tmp_path.iterdir()) == []
    env.close()


def test_replayer_is_deterministic() -> None:
    env = BlueSkyParallelEnv(engine="fake", config=_cfg())
    env.reset(seed=3)
    while env.agents:
        env.step({a: HOLD.copy() for a in env.agents})
    action_log = list(env._action_log)
    final_sim_time = env.sim_time
    final_snap = env.last_snapshot()
    scenario = env._scenario
    env.close()
    replayer = Replayer(config=_cfg(), engine="fake")
    record = replayer.replay(scenario, action_log)
    assert record.metrics["sim_time"] == final_sim_time
    traj = record.metrics["trajectory"]
    assert np.allclose(traj["x"][-1], final_snap.x)
    assert np.allclose(traj["y"][-1], final_snap.y)
    assert record.scenario_fingerprint == scenario.fingerprint


def test_replayer_handles_dynamic_agent_counts() -> None:
    cfg = {
        "scenario": {"name": "dense", "n_aircraft": 10, "seed": 0},
        "termination": {"los_tolerance": 100.0},
    }
    env = BlueSkyParallelEnv(engine="fake", config=cfg)
    env.reset(seed=0)
    snapshots = []
    while env.agents:
        env.step({a: HOLD.copy() for a in env.agents})
        snapshots.append(env.last_snapshot())
    action_log = list(env._action_log)
    scenario = env._scenario
    env.close()

    assert len({s.n for s in snapshots}) > 1
    replayer = Replayer(config=cfg, engine="fake")
    record = replayer.replay(scenario, action_log)
    traj = record.metrics["trajectory"]
    assert traj["x"].shape[0] == len(snapshots)
    assert traj["x"].shape[1] == max(s.n for s in snapshots)
    assert np.allclose(traj["x"][-1, : snapshots[-1].n], snapshots[-1].x)
    assert np.isnan(traj["x"][-1, snapshots[-1].n :]).all()


def test_safety_monitor_counts() -> None:
    from bluesky_pettingzoo.core.types import StateSnapshot

    def snap(xs, ys, alt):
        n = len(xs)
        z = np.zeros(n)
        return StateSnapshot(
            sim_time=5.0, ids=[f"AC{i:03d}" for i in range(n)],
            x=np.array(xs, dtype=float), y=np.array(ys, dtype=float),
            alt=np.array(alt, dtype=float), gs=np.full(n, 200.0), hdg=z, vs=z,
            active=np.ones(n, dtype=bool), target_hdg=z, target_spd=np.full(n, 200.0),
            target_alt=np.array(alt, dtype=float), target_vs=z, wp_x=z, wp_y=z, wp_alt=z,
            dist_to_goal=z, progress=z, planned_elapsed=z, xtrack_error=z,
        )

    mon = SafetyMonitor()
    mon.update(snap([0.0, 2000.0], [0.0, 0.0], [10000.0, 10000.0]))  # LoS 非碰撞
    mon.update(snap([0.0, 2000.0], [0.0, 0.0], [10000.0, 10000.0]))  # 去重
    s = mon.summary()
    assert s["los_count"] == 1 and s["collision_count"] == 0
    mon.update(snap([0.0, 100.0], [0.0, 0.0], [10000.0, 10000.0]))
    s2 = mon.summary()
    assert s2["collision_count"] == 1
    assert len(mon.events()) == 2


def test_evaluator_and_exporter(tmp_path) -> None:
    ev = Evaluator(config=_cfg(), engine="fake", seeds=[0, 1])
    records = ev.run(policy=RandomPolicy(0))
    assert len(records) == 2
    agg = ev.aggregate(records)
    assert "collision_count" in agg and agg["collision_count"]["n"] == 2.0
    csv_path = tmp_path / "metrics.csv"
    json_path = tmp_path / "metrics.json"
    npz_path = tmp_path / "traj.npz"
    Exporter.to_csv(records, csv_path)
    Exporter.to_json(records, json_path)
    Exporter.to_npz({"x": np.zeros((2, 3))}, npz_path)
    assert csv_path.exists() and json_path.exists() and npz_path.exists()
    header = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert "collision_count" in header and "env_steps_per_sec" in header
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(data) == 2 and "metrics" in data[0]


def test_metrics_aggregator() -> None:
    mean, std = MetricsAggregator.mean_std([1.0, 2.0, 3.0])
    assert mean == 2.0 and std > 0
    lo, hi = MetricsAggregator.confidence_interval([1.0, 2.0, 3.0])
    assert lo < mean < hi
    groups = MetricsAggregator.group_by([{"k": "a"}, {"k": "b"}, {"k": "a"}], "k")
    assert len(groups["a"]) == 2
