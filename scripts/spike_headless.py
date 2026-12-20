"""M0 探针：探明 BlueSky 无界面 API（初始化/创建/指令/推进/状态/清理）。

运行：`mise run spike:headless` 或 `uv run python scripts/spike_headless.py`
"""
from __future__ import annotations

import numpy as np


def main() -> None:
    import bluesky as bs
    from bluesky.core import simtime

    bs.init(mode="sim", detached=True)
    print("[1] init ok: state=", bs.sim.state, "ntraf=", bs.traf.ntraf, "simdt=", bs.sim.simdt)

    # 设定步长 dt_sim = 0.1 s
    simtime.setdt(0.1)
    bs.sim.simdt = 0.1

    # 创建 2 架飞机（alt m，spd 为 CAS kts）
    kts = 0.514444
    bs.traf.cre("AC000", "A320", 52.0, 4.0, 90.0, 10000.0, 250.0 * kts)
    bs.traf.cre("AC001", "A320", 52.2, 4.2, 180.0, 10000.0, 250.0 * kts)
    print("[2] created:", bs.traf.id, "alt=", bs.traf.alt, "gs=", bs.traf.gs)

    # 推进 1000 步
    for _ in range(1000):
        bs.sim.step()
    print(
        "[3] after 1000 steps: simt=",
        round(bs.sim.simt, 3),
        "lat=",
        np.round(bs.traf.lat, 5),
        "lon=",
        np.round(bs.traf.lon, 5),
        "gs=",
        np.round(bs.traf.gs, 3),
    )

    # 下发航向/速度/垂直指令
    bs.traf.ap.selhdgcmd(0, 180.0)
    bs.traf.ap.selspdcmd(0, 280.0)
    bs.traf.ap.selaltcmd(0, 11000.0, 5.0)
    for _ in range(200):
        bs.sim.step()
    print(
        "[4] after commands: hdg=",
        np.round(bs.traf.hdg, 3),
        "gs=",
        np.round(bs.traf.gs, 3),
        "alt=",
        np.round(bs.traf.alt, 3),
        "vs=",
        np.round(bs.traf.vs, 3),
        "selspd=",
        bs.traf.selspd,
    )

    # 清理/重置
    bs.sim.reset()
    print("[5] after reset: state=", bs.sim.state, "ntraf=", bs.traf.ntraf, "simt=", bs.sim.simt)
    print("SPIKE_OK")


if __name__ == "__main__":
    main()
