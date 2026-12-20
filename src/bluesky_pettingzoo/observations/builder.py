"""KnnObservationBuilder：own(13) + K 近邻(11) + neighbor_mask。"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces

from bluesky_pettingzoo.core.geo import wrap_180
from bluesky_pettingzoo.core.types import StateSnapshot
from bluesky_pettingzoo.observations.cpa import CpaCalculator
from bluesky_pettingzoo.observations.normalizer import FeatureNormalizer
from bluesky_pettingzoo.observations.selector import NeighborSelector

OWN_FEATURES = [
    "x", "y", "alt", "gs", "sin_hdg", "cos_hdg", "vs",
    "dist_to_next_wp", "bearing_error", "hdg_error", "spd_error", "alt_error", "progress",
]
NEIGHBOR_FEATURES = [
    "dx", "dy", "dz", "dvx", "dvy", "dvz", "sin_dhdg", "cos_dhdg",
    "cpa", "tcpa", "in_window",
]
F_OWN = len(OWN_FEATURES)
F_NB = len(NEIGHBOR_FEATURES)


class KnnObservationBuilder:
    def __init__(
        self,
        k: int = 5,
        obs_range: float = 40000.0,
        horizon: float = 300.0,
        sep_horizontal: float = 9260.0,
        criterion: str = "risk",
        scales: dict[str, float] | None = None,
    ) -> None:
        self.k = int(k)
        self.obs_range = float(obs_range)
        self.horizon = float(horizon)
        self.sep_horizontal = float(sep_horizontal)
        self.criterion = criterion
        self.scales = {
            "x": 40000.0, "y": 40000.0, "alt": 12000.0, "gs": 300.0, "vs": 15.0,
            "dist": 40000.0, "angle": 180.0, "spd_err": 100.0, "alt_err": 1000.0,
            "rel_pos": 40000.0, "rel_alt": 2000.0, "rel_vel": 100.0,
        }
        if scales:
            self.scales.update({k: float(v) for k, v in scales.items()})
        self.cpa = CpaCalculator(
            horizon=self.horizon, d_max=self.obs_range, sep_horizontal=self.sep_horizontal
        )
        self.selector = NeighborSelector(criterion=criterion)
        own_scales = np.asarray(
            [
                self.scales["x"], self.scales["y"], self.scales["alt"], self.scales["gs"],
                1.0, 1.0, self.scales["vs"], self.scales["dist"], self.scales["angle"],
                self.scales["angle"], self.scales["spd_err"], self.scales["alt_err"], 1.0,
            ],
            dtype=np.float64,
        )
        nb_scales = np.asarray(
            [
                self.scales["rel_pos"], self.scales["rel_pos"], self.scales["rel_alt"],
                self.scales["rel_vel"], self.scales["rel_vel"], self.scales["vs"],
                1.0, 1.0, 1.0, 1.0, 1.0,
            ],
            dtype=np.float64,
        )
        self._own_norm = FeatureNormalizer(own_scales)
        self._nb_norm = FeatureNormalizer(nb_scales)

    def space(self) -> spaces.Space:
        return spaces.Dict(
            {
                "own": spaces.Box(-1.0, 1.0, shape=(F_OWN,), dtype=np.float32),
                "neighbors": spaces.Box(-1.0, 1.0, shape=(self.k, F_NB), dtype=np.float32),
                "neighbor_mask": spaces.MultiBinary(self.k),
            }
        )

    def feature_names(self) -> list[str]:
        return [f"own.{n}" for n in OWN_FEATURES] + [
            f"neighbors.{n}" for n in NEIGHBOR_FEATURES
        ] + ["neighbor_mask"]

    def out_of_range_count(self) -> int:
        return self._own_norm.out_of_range_count() + self._nb_norm.out_of_range_count()

    def _own_features(self, snap: StateSnapshot, idx: np.ndarray) -> np.ndarray:
        x = snap.x[idx]
        y = snap.y[idx]
        alt = snap.alt[idx]
        gs = snap.gs[idx]
        hdg = snap.hdg[idx]
        vs = snap.vs[idx]
        rad = np.radians(hdg)
        wp_x = snap.wp_x[idx]
        wp_y = snap.wp_y[idx]
        dist_next = np.hypot(wp_x - x, wp_y - y)
        bearing = np.degrees(np.arctan2(wp_x - x, wp_y - y)) % 360.0
        bearing_err = wrap_180(bearing - hdg)
        hdg_err = wrap_180(snap.target_hdg[idx] - hdg)
        spd_err = snap.target_spd[idx] - gs
        alt_err = snap.target_alt[idx] - alt
        raw = np.stack(
            [
                x, y, alt, gs, np.sin(rad), np.cos(rad), vs,
                dist_next, bearing_err, hdg_err, spd_err, alt_err, snap.progress[idx],
            ],
            axis=1,
        )
        return self._own_norm.transform(raw)

    def _neighbor_features(
        self, snap: StateSnapshot, idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        a = len(idx)
        m = snap.n
        x, y, alt = snap.x, snap.y, snap.alt
        gs, hdg = snap.gs, snap.hdg
        rad = np.radians(hdg)
        vx = gs * np.sin(rad)
        vy = gs * np.cos(rad)
        vs = snap.vs

        dx = x[None, :] - x[idx][:, None]
        dy = y[None, :] - y[idx][:, None]
        dz = alt[None, :] - alt[idx][:, None]
        dvx = vx[None, :] - vx[idx][:, None]
        dvy = vy[None, :] - vy[idx][:, None]
        dvz = vs[None, :] - vs[idx][:, None]
        rel_pos = np.stack([dx, dy], axis=-1)
        rel_vel = np.stack([dvx, dvy], axis=-1)
        cpa_n, tcpa_n, in_window = self.cpa.compute(rel_pos, rel_vel)

        row = np.arange(a)[:, None]
        col = np.arange(m)[None, :]
        valid = snap.active[None, :] & (col != idx[:, None]) & (np.hypot(dx, dy) <= self.obs_range)
        risk = self.selector.score(dx, dy, dz, cpa_n, tcpa_n, in_window)
        risk = np.where(valid, risk, -np.inf)
        order, mask = self.selector.select(risk, valid, self.k)

        dhdg = hdg[order] - hdg[idx][:, None]
        drad = np.radians(dhdg)
        raw = np.stack(
            [
                dx[row, order], dy[row, order], dz[row, order],
                dvx[row, order], dvy[row, order], dvz[row, order],
                np.sin(drad), np.cos(drad),
                cpa_n[row, order], tcpa_n[row, order], in_window[row, order].astype(np.float64),
            ],
            axis=-1,
        )
        raw = np.where(mask[..., None], raw, 0.0)
        return self._nb_norm.transform(raw), mask

    def build(self, snap: StateSnapshot, active_ids: list[str]) -> dict[str, dict[str, np.ndarray]]:
        if not active_ids:
            return {}
        idx = snap.indices_of(active_ids)
        own = self._own_features(snap, idx)
        nb, mask = self._neighbor_features(snap, idx)
        out: dict[str, dict[str, np.ndarray]] = {}
        for k, aid in enumerate(active_ids):
            out[aid] = {
                "own": own[k].astype(np.float32),
                "neighbors": nb[k].astype(np.float32),
                "neighbor_mask": mask[k].astype(np.int8),
            }
        return out
