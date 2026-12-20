"""E2 对照组：原生 BlueSky 运行相同初始条件与指令，记录决策边界状态。

由 experiments/e2_fidelity.py 以子进程调用，输出 JSON 到 stdout。
"""
from __future__ import annotations

import json
import sys

import numpy as np


def run_reference(decision_interval: float = 5.0, dt_sim: float = 0.1, steps: int = 20) -> dict:
    import bluesky as bs
    from bluesky.core import simtime

    ref_lat, ref_lon = 52.0, 4.0
    # 两架交叉飞机：起点与终点（局部坐标 m）
    specs = [
        {"id": "AC000", "start": (-20000.0, 0.0), "end": (20000.0, 0.0), "alt": 10000.0, "spd": 220.0},
        {"id": "AC001", "start": (0.0, -20000.0), "end": (0.0, 20000.0), "alt": 10000.0, "spd": 220.0},
    ]
    bs.init(mode="sim", detached=True)
    bs.sim.reset()
    simtime.setdt(dt_sim)
    bs.sim.simdt = dt_sim
    from bluesky.tools.aero import vtas2cas

    from bluesky_pettingzoo.core.geo import local_to_latlon

    for sp in specs:
        lat, lon = local_to_latlon(sp["start"][0], sp["start"][1], ref_lat, ref_lon)
        dx = sp["end"][0] - sp["start"][0]
        dy = sp["end"][1] - sp["start"][1]
        hdg = float(np.degrees(np.arctan2(dx, dy)) % 360.0)
        cas = float(vtas2cas(np.asarray([sp["spd"]]), np.asarray([sp["alt"]]))[0])
        bs.traf.cre(sp["id"], "A320", lat, lon, hdg, sp["alt"], cas)

    n_sub = int(round(decision_interval / dt_sim))
    samples = []
    for _step in range(steps):
        for _ in range(n_sub):
            bs.sim.step()
        row = []
        for acid in [s["id"] for s in specs]:
            idx = list(bs.traf.id).index(acid)
            lat = float(bs.traf.lat[idx])
            lon = float(bs.traf.lon[idx])
            # 投影回局部坐标
            from bluesky_pettingzoo.core.geo import latlon_to_local

            lx, ly = latlon_to_local(lat, lon, ref_lat, ref_lon)
            row.append(
                {
                    "id": acid,
                    "x": lx,
                    "y": ly,
                    "alt": float(bs.traf.alt[idx]),
                    "gs": float(bs.traf.gs[idx]),
                    "hdg": float(bs.traf.hdg[idx]),
                }
            )
        samples.append({"sim_time": float(bs.sim.simt), "aircraft": row})
    bs.sim.reset()
    return {"dt_sim": dt_sim, "decision_interval": decision_interval, "samples": samples}


if __name__ == "__main__":
    di = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    st = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    print(json.dumps(run_reference(di, 0.1, st)))
