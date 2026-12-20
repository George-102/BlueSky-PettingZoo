"""记录：轨迹、事件与 episode 结果（默认关闭）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from bluesky_pettingzoo.core.types import EpisodeRecord, Event, StateSnapshot


class TrajectoryStore:
    def __init__(self) -> None:
        self.t: list[float] = []
        self.rows: list[dict[str, np.ndarray]] = []
        self.max_n = 0

    def append(self, snap: StateSnapshot) -> None:
        self.t.append(float(snap.sim_time))
        self.rows.append(
            {
                "x": snap.x.copy(), "y": snap.y.copy(), "alt": snap.alt.copy(),
                "hdg": snap.hdg.copy(), "gs": snap.gs.copy(), "vs": snap.vs.copy(),
            }
        )
        self.max_n = max(self.max_n, snap.n)

    def to_arrays(self) -> dict[str, np.ndarray]:
        t = len(self.t)
        n = self.max_n
        out: dict[str, np.ndarray] = {"t": np.asarray(self.t, dtype=np.float64)}
        for key in ("x", "y", "alt", "hdg", "gs", "vs"):
            arr = np.full((t, n), np.nan, dtype=np.float64)
            for i, row in enumerate(self.rows):
                arr[i, : len(row[key])] = row[key]
            out[key] = arr
        return out

    def to_npz(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.to_arrays())  # type: ignore[arg-type]


class EventLog:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def append(self, event: Event) -> None:
        self.events.append(
            {"type": type(event).__name__, "sim_time": event.sim_time, "aircraft_id": event.aircraft_id}
        )

    def to_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps(self.events, ensure_ascii=False, indent=2), encoding="utf-8"
        )


class Recorder:
    """实现 MetricsSink 与 EventSubscriber；enabled=False 时不产生文件。"""

    def __init__(self, enabled: bool = False, out_dir: str | Path = "results/recordings", prefix: str = "episode") -> None:
        self.enabled = bool(enabled)
        self.out_dir = Path(out_dir)
        self.prefix = prefix
        self._traj = TrajectoryStore()
        self._events = EventLog()
        self._last_snap: StateSnapshot | None = None
        self._last_obs: dict[str, Any] = {}
        self._last_rewards: dict[str, float] = {}

    def reset(self) -> None:
        self._traj = TrajectoryStore()
        self._events = EventLog()
        self._last_snap = None
        self._last_obs = {}
        self._last_rewards = {}

    def on_events(self, events: list[Event], sim_time: float) -> None:
        if not self.enabled:
            return
        for e in events:
            self._events.append(e)

    def on_step(self, snap, obs, rewards, terms, terminations, truncations, infos) -> None:
        if not self.enabled:
            return
        self._traj.append(snap)
        self._last_snap = snap
        self._last_obs = obs
        self._last_rewards = rewards

    def on_episode_end(self, record: EpisodeRecord) -> None:
        if not self.enabled:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        base = f"{self.prefix}_{record.episode_id:04d}"
        self._events.to_json(self.out_dir / f"{base}_events.json")
        self._traj.to_npz(self.out_dir / f"{base}_trajectory.npz")
        payload = {
            "episode_id": record.episode_id,
            "seed": record.seed,
            "scenario_fingerprint": record.scenario_fingerprint,
            "steps": record.steps,
            "metrics": record.metrics,
            "action_log": record.action_log,
        }
        (self.out_dir / f"{base}_record.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.flush()

    def flush(self) -> None:
        return None
