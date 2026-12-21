"""按实验协议运行训练/评估（阶段二入口）。

用法：
  uv run python experiments/run_protocol.py experiments/protocols/tier_a.yaml
  uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml --device cuda
  uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml --scenarios crossing --methods ippo
  uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml --resume --max-retries 2

产物：
  <out>（默认 <out_root>/<name>.json）、<out_root>/<name>_run_meta.json
  以及每个 run 的目录 <out_root>/runs/<exp>/<scenario>/<method>/seed<k>/
  （config.json / progress.json / checkpoint.pt / train_history.json / eval.json / run.log）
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
    parser.add_argument(
        "--resume", action="store_true",
        help="续训：跳过 status=done 的 run，未完成的 run 从 checkpoint 继续",
    )
    parser.add_argument(
        "--max-retries", type=int, default=0,
        help="单个 run 失败后的重试次数；超过后标记 abandoned 并拒绝汇总",
    )
    parser.add_argument(
        "--checkpoint-every", type=int, default=1,
        help="每 N 个 rollout 落一次 checkpoint（默认 1）",
    )
    parser.add_argument(
        "--in-process", action="store_true",
        help="不做子进程隔离（调试用；默认每个 run 在独立子进程执行）",
    )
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
        resume=args.resume,
        isolated=not args.in_process,
        max_retries=args.max_retries,
        checkpoint_every=args.checkpoint_every,
    )


if __name__ == "__main__":
    main()
