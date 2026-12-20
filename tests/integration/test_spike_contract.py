"""M0 契约测试：验证 D1（单进程单实例）与 D2（时间可控）。

需要真实 BlueSky 引擎：`uv run pytest tests/integration/test_spike_contract.py -v`
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def bs_engine():
    import bluesky as bs

    if bs.traf is None:
        bs.init(mode="sim", detached=True)
    return bs


class SpikeEngine:
    """最小引擎包装，仅用于 M0 契约验证。"""

    def __init__(self, bs_module) -> None:
        self.bs = bs_module
        self.dt_sim = 0.1
        self.decision_interval = 5.0

    def configure(self, dt_sim: float, decision_interval: float) -> None:
        ratio = decision_interval / dt_sim
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(
                f"decision_interval/dt_sim must be integer, got {decision_interval}/{dt_sim}"
            )
        self.dt_sim = dt_sim
        self.decision_interval = decision_interval

    def reset(self, seed: int = 42) -> None:
        from bluesky.core import simtime

        bs = self.bs
        bs.sim.reset()
        simtime.setdt(self.dt_sim)
        bs.sim.simdt = self.dt_sim
        rng = np.random.default_rng(seed)
        lat0 = 52.0 + rng.uniform(-0.05, 0.05)
        bs.traf.cre("AC000", "A320", lat0, 4.0, 90.0, 10000.0, 128.0)
        bs.traf.cre("AC001", "A320", 52.2, 4.2, 180.0, 10000.0, 128.0)

    def advance(self, dt: float) -> None:
        assert abs(dt - self.dt_sim) < 1e-12
        self.bs.sim.step()

    def snapshot(self) -> np.ndarray:
        bs = self.bs
        return np.concatenate(
            [
                np.asarray(bs.traf.lat, dtype=float),
                np.asarray(bs.traf.lon, dtype=float),
                np.asarray(bs.traf.alt, dtype=float),
                np.asarray(bs.traf.gs, dtype=float),
                np.asarray(bs.traf.hdg, dtype=float),
            ]
        )


def test_reset_is_deterministic(bs_engine):
    """连续 reset 100 次，初始状态必须逐位一致。"""
    eng = SpikeEngine(bs_engine)
    states = []
    for _ in range(100):
        eng.reset(seed=42)
        states.append(eng.snapshot())
    for s in states[1:]:
        assert (s == states[0]).all()


def test_same_process_instances_share_global_state(bs_engine):
    """同进程内两个包装实例共享全局 traf，证明必须单进程单实例（D1）。"""
    a = SpikeEngine(bs_engine)
    b = SpikeEngine(bs_engine)
    a.reset(seed=1)
    snap_a = a.snapshot()
    b.reset(seed=2)
    # 同一全局状态被 b 覆盖，a 读到的已是 b 的状态
    assert not (a.snapshot() == snap_a).all()
    assert bs_engine.traf is bs_engine.traf


def test_non_integer_ratio_is_rejected(bs_engine):
    """decision_interval / dt_sim 非整数必须报错。"""
    eng = SpikeEngine(bs_engine)
    with pytest.raises(ValueError):
        eng.configure(dt_sim=0.1, decision_interval=0.15)


def test_sim_time_advances_by_dt(bs_engine):
    """每次 advance 后仿真时间按 dt 精确推进。"""
    eng = SpikeEngine(bs_engine)
    eng.reset(seed=7)
    eng.advance(0.1)
    t0 = bs_engine.sim.simt
    for _ in range(9):
        eng.advance(0.1)
    assert abs(bs_engine.sim.simt - t0 - 0.9) < 1e-9
