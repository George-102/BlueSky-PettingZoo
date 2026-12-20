"""导出 CSV / JSON / NPZ。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from bluesky_pettingzoo.core.types import EpisodeRecord


def _record_to_row(record: EpisodeRecord) -> dict[str, Any]:
    row: dict[str, Any] = {
        "episode_id": record.episode_id,
        "seed": record.seed,
        "scenario_fingerprint": record.scenario_fingerprint,
        "steps": record.steps,
    }
    for k, v in record.metrics.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            row[k] = v
    return row


class Exporter:
    @staticmethod
    def to_csv(records: list[EpisodeRecord], path: str | Path) -> None:
        import csv

        rows = [_record_to_row(r) for r in records]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fields: list[str] = []
        for row in rows:
            for k in row:
                if k not in fields:
                    fields.append(k)
        with Path(path).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    @staticmethod
    def to_json(records: list[EpisodeRecord], path: str | Path) -> None:
        payload = [
            {
                "episode_id": r.episode_id,
                "seed": r.seed,
                "scenario_fingerprint": r.scenario_fingerprint,
                "steps": r.steps,
                "metrics": {
                    k: v
                    for k, v in r.metrics.items()
                    if isinstance(v, (int, float, str, bool)) or v is None
                },
            }
            for r in records
        ]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def to_npz(trajectories: dict[str, np.ndarray], path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **trajectories)  # type: ignore[arg-type]
