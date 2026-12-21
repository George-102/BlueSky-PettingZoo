"""按实验协议运行训练/评估（阶段二入口）。

用法：
  uv run python experiments/run_protocol.py experiments/protocols/tier_a.yaml
  uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml --device cuda
  uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml --scenarios crossing --methods ippo

产物：
  <out>（默认 <out_root>/<name>.json）与 <out_root>/<name>_run_meta.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from bluesky_pettingzoo.config.protocol import ALLOWED_DEVICES, load_protocol
from bluesky_pettingzoo.experiment.runner import run_protocol

ROOT = Path(__file__).resolve().parents[1]


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="按实验协议运行训练/评估（阶段二）")
    parser.add_argument("protocol", help="协议 YAML 路径")
    parser.add_argument(
        "--device",
        default="",
        choices=("", *ALLOWED_DEVICES),
        help="覆盖协议中的 device（cpu 或 cuda）；留空则用协议值",
    )
    parser.add_argument("--scenarios", default="", help="只跑指定场景（逗号分隔）")
    parser.add_argument("--methods", default="", help="只跑指定方法（逗号分隔）")
    parser.add_argument("--max-runs", type=int, default=0, help="最多执行前 N 个 run（0 表示全部）")
    parser.add_argument("--out", default="", help="结果 JSON 路径（默认 <out_root>/<name>.json）")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    protocol = load_protocol(args.protocol)
    device = args.device or protocol.device
    out = Path(args.out) if args.out else ROOT / protocol.out_root / f"{protocol.name}.json"
    meta = out.parent / f"{protocol.name}_run_meta.json"
    return run_protocol(
        protocol,
        device=device,
        scenarios=_csv(args.scenarios) or None,
        methods=_csv(args.methods) or None,
        max_runs=args.max_runs or None,
        out_path=out,
        meta_path=meta,
    )


if __name__ == "__main__":
    main()
