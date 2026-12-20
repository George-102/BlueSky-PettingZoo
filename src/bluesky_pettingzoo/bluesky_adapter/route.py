"""航路跟踪：下一航点、剩余距离、进度、计划用时与横向偏离。"""
from __future__ import annotations

import math
from dataclasses import dataclass

from bluesky_pettingzoo.core.geo import bearing_deg, latlon_to_local
from bluesky_pettingzoo.core.types import EngineConfig, Waypoint


@dataclass
class RouteInfo:
    wp_x: float = 0.0
    wp_y: float = 0.0
    wp_alt: float = 0.0
    dist_to_next: float = 0.0
    bearing_to_wp: float = 0.0
    dist_to_goal: float = 0.0
    progress: float = 0.0
    planned_elapsed: float = 0.0
    xtrack_error: float = 0.0
    completed: bool = False


class RouteTracker:
    """按局部平面坐标跟踪一条由航点组成的计划航迹。"""

    def __init__(
        self,
        waypoints: list[Waypoint],
        cfg: EngineConfig,
        planned_speed: float,
    ) -> None:
        self.radius = float(cfg.waypoint_radius)
        self.planned_speed = max(float(planned_speed), 1e-3)
        self.wps: list[tuple[float, float, float]] = []
        for wp in waypoints:
            x, y = latlon_to_local(wp.lat, wp.lon, cfg.ref_lat, cfg.ref_lon)
            self.wps.append((x, y, float(wp.alt)))
        self.seg_lens: list[float] = []
        self.cum_lens: list[float] = [0.0]
        for a, b in zip(self.wps[:-1], self.wps[1:], strict=False):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            self.seg_lens.append(seg)
            self.cum_lens.append(self.cum_lens[-1] + seg)
        self.total_len = self.cum_lens[-1] if self.cum_lens else 0.0
        self.idx = 1 if len(self.wps) >= 2 else 0
        self.completed = False

    def update(self, x: float, y: float, alt: float, gs: float) -> RouteInfo:
        info = RouteInfo()
        if not self.wps:
            return info
        last = len(self.wps) - 1
        # 到达当前目标航点则推进（到达终点则完成）
        while self.idx < last:
            wx, wy, _ = self.wps[self.idx]
            if math.hypot(wx - x, wy - y) <= self.radius:
                self.idx += 1
            else:
                break
        tx, ty, talt = self.wps[self.idx]
        d_next = math.hypot(tx - x, ty - y)
        if self.idx == last and d_next <= self.radius:
            self.completed = True

        gx, gy, _ = self.wps[-1]
        dist_goal = math.hypot(gx - x, gy - y)

        # 最近航段投影：同时得到已飞距离与横向偏离
        if self.total_len <= 1e-9:
            flown = 0.0
            xtrack = dist_goal
        else:
            best_d2 = float("inf")
            best_flown = 0.0
            for i, seg_len in enumerate(self.seg_lens):
                ax, ay, _ = self.wps[i]
                bx, by, _ = self.wps[i + 1]
                vx, vy = bx - ax, by - ay
                if seg_len <= 1e-9:
                    t = 0.0
                else:
                    t = ((x - ax) * vx + (y - ay) * vy) / (seg_len * seg_len)
                    t = max(0.0, min(1.0, t))
                px, py = ax + t * vx, ay + t * vy
                d2 = (x - px) ** 2 + (y - py) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_flown = self.cum_lens[i] + t * seg_len
            flown = best_flown
            xtrack = math.sqrt(max(best_d2, 0.0))

        if self.completed:
            progress = 1.0
        elif self.total_len <= 1e-9:
            progress = 1.0
        else:
            progress = max(0.0, min(1.0, flown / self.total_len))

        info.wp_x, info.wp_y, info.wp_alt = tx, ty, talt
        info.dist_to_next = d_next
        info.bearing_to_wp = bearing_deg(tx - x, ty - y)
        info.dist_to_goal = dist_goal
        info.progress = progress
        info.planned_elapsed = flown / self.planned_speed
        info.xtrack_error = xtrack
        info.completed = self.completed
        return info
