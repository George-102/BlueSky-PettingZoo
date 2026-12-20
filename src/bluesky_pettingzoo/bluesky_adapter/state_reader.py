"""状态读取：批量读取 BlueSky 飞机状态并投影到局部平面坐标。"""
from __future__ import annotations

import numpy as np

from bluesky_pettingzoo.core.geo import latlon_to_local


class StateReader:
    def __init__(self, ref_lat: float, ref_lon: float) -> None:
        self.ref_lat = float(ref_lat)
        self.ref_lon = float(ref_lon)

    def read_ids(self) -> list[str]:
        import bluesky as bs

        return [str(x) for x in bs.traf.id]

    def read_all(self, ids: list[str]) -> dict[str, np.ndarray]:
        """按给定 id 顺序读取状态数组（局部 x/y、alt、gs、hdg、vs）。"""
        import bluesky as bs

        n = len(ids)
        x = np.zeros(n, dtype=np.float64)
        y = np.zeros(n, dtype=np.float64)
        alt = np.zeros(n, dtype=np.float64)
        gs = np.zeros(n, dtype=np.float64)
        hdg = np.zeros(n, dtype=np.float64)
        vs = np.zeros(n, dtype=np.float64)
        engine_ids = list(bs.traf.id)
        lookup = {aid: i for i, aid in enumerate(engine_ids)}
        for k, aid in enumerate(ids):
            j = lookup.get(aid)
            if j is None:
                continue
            lat = float(bs.traf.lat[j])
            lon = float(bs.traf.lon[j])
            lx, ly = latlon_to_local(lat, lon, self.ref_lat, self.ref_lon)
            x[k], y[k] = lx, ly
            alt[k] = float(bs.traf.alt[j])
            gs[k] = float(bs.traf.gs[j])
            hdg[k] = float(bs.traf.hdg[j])
            vs[k] = float(bs.traf.vs[j])
        return {"x": x, "y": y, "alt": alt, "gs": gs, "hdg": hdg, "vs": vs}
