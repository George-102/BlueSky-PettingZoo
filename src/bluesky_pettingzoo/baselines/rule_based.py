"""规则基线：航路跟随 + CPA/TCPA 阈值避让（水平偏置 + 垂直分离）。"""
from __future__ import annotations

import math

import numpy as np

from bluesky_pettingzoo.baselines.policy import Policy

HOLD = (2, 1, 1)
HEADING_DELTAS = (-20.0, -5.0, 0.0, 5.0, 20.0)
REL_ALT_SCALE = 2000.0
VS_SCALE = 15.0


def _allowed(mask: np.ndarray, preferred: int, fallback: int) -> int:
    m = np.asarray(mask)
    if m[preferred] == 1:
        return preferred
    if m[fallback] == 1:
        return fallback
    allowed = np.flatnonzero(m == 1)
    return int(allowed[0]) if allowed.size else fallback


class RuleBasedPolicy(Policy):
    def __init__(
        self,
        t_warn: float = 105.0,
        d_sep: float = 12000.0,
        horizon: float = 300.0,
        obs_range: float = 40000.0,
    ) -> None:
        self.t_warn = float(t_warn)
        self.d_sep = float(d_sep)
        self.horizon = float(horizon)
        self.obs_range = float(obs_range)

    def _next_waypoint_bearing(self, obs: dict[str, np.ndarray]) -> float:
        own = obs["own"]
        sin_h, cos_h = float(own[4]), float(own[5])
        hdg = math.degrees(math.atan2(sin_h, cos_h)) % 360.0
        return hdg + float(own[8]) * 180.0

    def _resolve_conflict(self, obs: dict[str, np.ndarray]) -> tuple[int, int] | None:
        """返回 (航向建议索引, 垂直建议索引)；无冲突返回 None。

        航向：邻机在右侧（dx>=0）则左转，否则右转；
        垂直：邻机在上方则下降，下方则爬升；同高时按相对方位奇偶对称分离，
        保证两机相遇时一升一降。
        """
        neighbors = obs["neighbors"]
        mask = obs["neighbor_mask"]
        for j in range(len(mask)):
            if not mask[j]:
                continue
            nb = neighbors[j]
            in_window = float(nb[10]) > 0.5
            cpa = float(nb[8]) * self.obs_range
            tcpa = float(nb[9]) * self.horizon
            if in_window and cpa < self.d_sep and tcpa < self.t_warn:
                dx = float(nb[0])
                dy = float(nb[1])
                dz = float(nb[2]) * REL_ALT_SCALE
                hdg_pref = 0 if dx >= 0.0 else 4
                if dz > 100.0:
                    vs_pref = 0  # 邻机在上方 -> 下降
                elif dz < -100.0:
                    vs_pref = 2  # 邻机在下方 -> 爬升
                else:
                    vs_pref = 2 if (dx + dy) >= 0.0 else 0
                return hdg_pref, vs_pref
        return None

    def act(self, obs: dict[str, np.ndarray], action_mask: tuple[np.ndarray, ...]) -> np.ndarray:
        mh, ms, mv = (np.asarray(m) for m in action_mask)
        own = obs["own"]
        route_error = float(own[8]) * 180.0  # 到下一航点方位 - 当前航向
        hdg_error = float(own[9]) * 180.0  # 当前目标航向 - 当前航向
        vs = float(own[6]) * VS_SCALE
        conflict = self._resolve_conflict(obs)
        if conflict is not None:
            hdg_pref, vs_pref = conflict
            target_rel = -45.0 if hdg_pref == 0 else 45.0
            vs_idx = _allowed(mv, vs_pref, HOLD[1])
        else:
            target_rel = route_error
            # 无冲突时缓慢回平飞
            if vs > 0.5:
                vs_idx = _allowed(mv, 0, HOLD[1])
            elif vs < -0.5:
                vs_idx = _allowed(mv, 2, HOLD[1])
            else:
                vs_idx = _allowed(mv, HOLD[1], HOLD[1])
        delta_needed = (target_rel - hdg_error + 180.0) % 360.0 - 180.0
        desired = min(range(5), key=lambda k: abs(HEADING_DELTAS[k] - delta_needed))
        hdg_idx = _allowed(mh, desired, HOLD[0])
        # 速度：默认保持；接近航点时减速以便捕获航点
        spd_idx = _allowed(ms, HOLD[1], HOLD[1])
        dist_next = float(own[7]) * self.obs_range
        gs = float(own[3]) * 300.0
        if dist_next < 12000.0 and gs > 130.0 and ms[0] == 1:
            spd_idx = 0
        return np.array([hdg_idx, spd_idx, vs_idx], dtype=np.int64)
