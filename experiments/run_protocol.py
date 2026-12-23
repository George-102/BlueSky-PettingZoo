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
from bluesky_pettingzoo.experiment.guard import RunLimits
from bluesky_pettingzoo.experiment.runner import run_protocol

ROOT = Path(__file__).resolve().parents[1]


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_shard(value: str) -> tuple[int, int]:
    """把 ``i/n``（1-based）解析为 runner 使用的 ``(index, count)``（0-based）。"""
    parts = value.split("/")
    if len(parts) != 2:
        raise ValueError(f"--shard 格式应为 i/n，得到 {value!r}")
    try:
        index, count = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(f"--shard 格式应为 i/n，得到 {value!r}") from exc
    if count < 1 or index < 1 or index > count:
        raise ValueError(f"--shard 必须满足 1 <= i <= n，得到 {value!r}")
    return index - 1, count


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
    parser.add_argument("--train-seeds", default="", help="只跑指定训练种子（逗号分隔）")
    parser.add_argument("--max-runs", type=int, default=0, help="最多执行前 N 个 run（0 表示全部）")
    parser.add_argument("--out", default="", help="结果 JSON 路径（默认 <out_root>/<name>.json）")
    parser.add_argument("--run-root", default="", help="run 目录根（默认结果 JSON 所在目录）")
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
        "--shard", default="1/1",
        help="run 级分片，格式 i/n（1-based，默认 1/1；多分片时自动写独立汇总文件）",
    )
    parser.add_argument(
        "--workers", type=int, default=0,
        help="并发 run 数（0 表示使用协议 workers；超过 CPU 核数会拒绝）",
    )
    parser.add_argument(
        "--in-process", action="store_true",
        help="不做子进程隔离（调试用；默认每个 run 在独立子进程执行）",
    )
    # 长跑资源守护（train-008）：均为可选，0 表示关闭对应项
    parser.add_argument(
        "--max-steps", type=int, default=0,
        help="单 run 步数上限，超过即熔断（0 表示关闭）",
    )
    parser.add_argument(
        "--max-wall-seconds", type=float, default=0.0,
        help="单 run 墙钟超时秒数，超过即熔断（0 表示关闭）",
    )
    parser.add_argument(
        "--memory-sample-every", type=int, default=0,
        help="每 N 个 rollout 采样一次 RSS 写入 resource.json（0 表示关闭）",
    )
    parser.add_argument(
        "--log-max-bytes", type=int, default=0,
        help="run.log 超过该字节数即轮转（0 表示关闭）",
    )
    parser.add_argument(
        "--log-backups", type=int, default=2,
        help="run.log 轮转保留的备份数（默认 2）",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    protocol = load_protocol(args.protocol)
    device = args.device or protocol.device
    shard_index, shard_count = parse_shard(args.shard)
    base_out = ROOT / protocol.out_root / f"{protocol.name}.json"
    suffix = f".shard{shard_index + 1}of{shard_count}" if shard_count > 1 else ""
    out = (
        Path(args.out)
        if args.out
        else base_out.with_name(f"{base_out.stem}{suffix}{base_out.suffix}")
    )
    meta = out.parent / f"{protocol.name}_run_meta{suffix}.json"
    return run_protocol(
        protocol,
        device=device,
        scenarios=_csv(args.scenarios) or None,
        methods=_csv(args.methods) or None,
        train_seeds=[int(s) for s in _csv(args.train_seeds)] or None,
        max_runs=args.max_runs or None,
        out_path=out,
        meta_path=meta,
        run_root=args.run_root or None,
        resume=args.resume,
        isolated=not args.in_process,
        max_retries=args.max_retries,
        checkpoint_every=args.checkpoint_every,
        shard_index=shard_index,
        shard_count=shard_count,
        max_workers=args.workers or None,
        limits=RunLimits(
            max_steps=args.max_steps,
            max_wall_seconds=args.max_wall_seconds,
            memory_sample_every=args.memory_sample_every,
            log_max_bytes=args.log_max_bytes,
            log_backups=args.log_backups,
        ),
    )


if __name__ == "__main__":
    main()
