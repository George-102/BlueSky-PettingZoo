"""同一 checkpoint 的评估路径一致性核验（marl-007）。

用法：
  uv run python scripts/check_eval_consistency.py experiments/protocols/mappo_norm_ablation.yaml \
      --checkpoint results/mappo_norm_ablation/runs/mappo_norm_ablation/crossing/mappo_norm/seed0/checkpoint.pt \
      --devices cpu,cuda

CPU 无 CUDA 时自动跳过 cuda 并记录在 skipped 字段；产物默认 results/eval_consistency.json。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.experiment.runner import compare_eval_devices

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="评估路径与设备一致性核验（marl-007）")
    parser.add_argument("protocol", help="实验协议 YAML 路径")
    parser.add_argument("--checkpoint", required=True, help="待评估 checkpoint.pt")
    parser.add_argument("--method", default="mappo_norm")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--devices", default="cpu,cuda", help="逗号分隔设备列表")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--out", default=str(ROOT / "results" / "eval_consistency.json"))
    args = parser.parse_args(argv)

    protocol = load_protocol(args.protocol)
    candidates = [
        r
        for r in protocol.expand_runs()
        if r.method == args.method and r.seed == args.seed
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"协议中匹配 method={args.method!r} seed={args.seed} 的 run 数量为 {len(candidates)}，"
            "必须唯一"
        )
    spec = candidates[0]

    requested = [d.strip() for d in args.devices.split(",") if d.strip()]
    available = [
        d for d in requested if d == "cpu" or (d == "cuda" and torch.cuda.is_available())
    ]
    skipped = [d for d in requested if d not in available]
    report = compare_eval_devices(
        protocol,
        spec,
        args.checkpoint,
        devices=tuple(available),
        tolerance=args.tolerance,
    )
    report.update(
        {
            "protocol_sha256": protocol.sha256(),
            "run_key": spec.key(),
            "checkpoint": str(args.checkpoint),
            "requested_devices": requested,
            "skipped_devices": skipped,
        }
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"written to {out}")
    return report


if __name__ == "__main__":
    main()
