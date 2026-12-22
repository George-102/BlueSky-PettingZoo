"""真实 BlueSky 适配层集成测试。"""
from __future__ import annotations

import numpy as np
import pytest

from bluesky_pettingzoo.bluesky_adapter.adapter import BlueSkyAdapter
from bluesky_pettingzoo.bluesky_adapter.units import UnitConverter
from bluesky_pettingzoo.core.geo import local_to_latlon
from bluesky_pettingzoo.core.types import (
    AircraftSpec,
    CommandBatch,
    EngineConfig,
    Waypoint,
)

pytestmark = pytest.mark.integration

CFG = EngineConfig()


def _spec(acid: str = "AC000", alt: float = 10000.0, speed: float = 220.0) -> AircraftSpec:
    ref_lat, ref_lon = CFG.ref_lat, CFG.ref_lon
    pts = [(-20000.0, 0.0), (20000.0, 0.0)]
    wps = []
    for x, y in pts:
        lat, lon = local_to_latlon(x, y, ref_lat, ref_lon)
        wps.append(Waypoint(lat=lat, lon=lon, alt=alt, speed=speed))
    return AircraftSpec(
        aircraft_id=acid,
        lat=wps[0].lat,
        lon=wps[0].lon,
        alt=alt,
        gs=speed,
        hdg=90.0,
        vs=0.0,
        waypoints=wps,
        cruise_speed=speed,
        cruise_alt=alt,
    )


@pytest.fixture()
def adapter():
    a = BlueSkyAdapter(config=CFG, dt_sim=0.1, alt_floor=1000.0, alt_ceiling=12000.0)
    a.reset(seed=0)
    yield a
    a.close()


def test_unit_converter_contract() -> None:
    assert UnitConverter.ft_to_m(1000.0) == pytest.approx(304.8)
    assert UnitConverter.m_to_ft(304.8) == pytest.approx(1000.0)
    assert UnitConverter.kts_to_ms(100.0) == pytest.approx(51.4444, rel=1e-4)
    assert UnitConverter.ms_to_kts(51.4444) == pytest.approx(100.0, rel=1e-4)
    assert UnitConverter.ftmin_to_ms(1000.0) == pytest.approx(5.08, rel=1e-6)
    assert UnitConverter.ms_to_ftmin(5.08) == pytest.approx(1000.0, rel=1e-6)


def test_snapshot_fields_and_progress(adapter: BlueSkyAdapter) -> None:
    adapter.create_aircraft(_spec())
    snap = adapter.snapshot()
    assert snap.ids == ["AC000"]
    assert snap.active.tolist() == [True]
    assert snap.x[0] == pytest.approx(-20000.0, abs=50.0)
    assert snap.y[0] == pytest.approx(0.0, abs=50.0)
    assert snap.alt[0] == pytest.approx(10000.0, abs=1.0)
    assert snap.progress[0] == pytest.approx(0.0, abs=0.05)
    assert snap.dist_to_goal[0] == pytest.approx(40000.0, abs=100.0)
    assert snap.xtrack_error[0] < 50.0
    for k in ("target_hdg", "target_spd", "target_alt", "target_vs", "wp_x", "wp_y", "wp_alt",
              "dist_to_goal", "progress", "planned_elapsed", "xtrack_error"):
        assert getattr(snap, k).shape == (1,)


def test_advance_moves_aircraft_and_progresses(adapter: BlueSkyAdapter) -> None:
    adapter.create_aircraft(_spec())
    for _ in range(50):
        events = adapter.advance(0.1)
        assert events == []
    snap = adapter.snapshot()
    assert snap.sim_time == pytest.approx(5.0, abs=1e-6)
    assert snap.x[0] > -19000.0
    assert snap.progress[0] > 0.0


def test_commands_change_targets_and_state(adapter: BlueSkyAdapter) -> None:
    adapter.create_aircraft(_spec())
    batch = CommandBatch(
        target_hdg=np.array([180.0]),
        target_spd=np.array([240.0]),
        target_vs=np.array([5.0]),
        clipped=np.zeros((1, 3), dtype=bool),
    )
    adapter.apply_commands(batch)
    for _ in range(100):
        adapter.advance(0.1)
    snap = adapter.snapshot()
    assert snap.target_hdg[0] == pytest.approx(180.0)
    assert snap.target_spd[0] == pytest.approx(240.0)
    assert snap.alt[0] > 10000.0
    assert snap.gs[0] > 220.0


def test_single_instance_constraint(adapter: BlueSkyAdapter) -> None:
    other = BlueSkyAdapter(config=CFG, dt_sim=0.1)
    with pytest.raises(RuntimeError):
        other.reset(seed=1)


def test_reset_clears_state(adapter: BlueSkyAdapter) -> None:
    adapter.create_aircraft(_spec())
    for _ in range(10):
        adapter.advance(0.1)
    adapter.reset(seed=1)
    snap = adapter.snapshot()
    assert snap.ids == []
    assert snap.sim_time == 0.0


def test_env_with_bluesky_engine_smoke() -> None:
    from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv

    env = BlueSkyParallelEnv(
        engine="bluesky",
        config={
            "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
            "termination": {"los_tolerance": 1000.0},
        },
    )
    try:
        obs, infos = env.reset(seed=0)
        assert env.agents
        actions = {a: np.array([2, 1, 1]) for a in env.agents}
        obs, rew, term, trunc, infos = env.step(actions)
        assert set(obs.keys()) >= set(env.agents)
        assert abs(env.last_snapshot().sim_time - 5.0) < 1e-6
    finally:
        env.close()


def test_parallel_sampler_with_bluesky_engine() -> None:
    """两个采样进程各自持有独立 BlueSky 实例，互不污染。"""
    from bluesky_pettingzoo.marl.networks import ActorNetwork
    from bluesky_pettingzoo.wrappers.multiprocess import ParallelRolloutSampler

    actor = ActorNetwork(k=5, hidden=[16, 16], value_head=False)
    cfg = {
        "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
        "termination": {"los_tolerance": 1000.0},
    }
    sampler = ParallelRolloutSampler(cfg, n_workers=2, engine="bluesky", k=5, hidden=[16, 16])
    out = sampler.collect_with_actor(actor, seeds=[0, 1], max_steps=2)
    assert len(out["results"]) == 2
    assert all(r["steps"] == 2 for r in out["results"])
    assert all(r["sim_time"] == pytest.approx(10.0) for r in out["results"])


def test_marl_training_on_bluesky_engine() -> None:
    """真实 BlueSky 引擎上的 MARL 训练冒烟：采集 → PPO 更新 → 损失有限且缓冲有效。"""
    import numpy as np

    from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
    from bluesky_pettingzoo.marl.ippo import IPPOTrainer
    from bluesky_pettingzoo.marl.mappo import MAPPOTrainer

    cfg = {
        "scenario": {"name": "crossing", "n_aircraft": 2, "seed": 0},
        "termination": {"los_tolerance": 100.0},
    }
    for cls in (IPPOTrainer, MAPPOTrainer):
        env = BlueSkyParallelEnv(engine="bluesky", config=cfg)
        trainer = cls(env=env, hidden=[16, 16], epochs=1, minibatch_size=16, seed=0, reward_scale=0.02)
        buf = trainer.collect(16, seed=1000)
        assert int(buf.valid.sum()) > 0
        stats = trainer.update(buf)
        assert np.isfinite(stats["total_loss"])
        assert np.isfinite(stats["value_loss"])
        env.close()
