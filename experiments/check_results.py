"""结果完整性与协议一致性校验器（stats-002）。

汇总与报表前自动核对：run 数量与协议展开集合一致（不重不漏）、每个 run
状态 done 且训练步数等于协议预算、协议哈希一致、run_meta 字段完整。
任一失败以非零码退出，不生成任何表与图。

用法：
    uv run python experiments/check_results.py \
        experiments/protocols/e4_real.yaml results/e4_real.json results/e4_real_run_meta.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.evaluation.run_meta import validate_run_meta
from bluesky_pettingzoo.experiment.run_store import STATUS_DONE

ROOT = Path(__file__).resolve().parents[1]


def _run_key(row: dict[str, Any]) -> str:
    return f"{row.get('scenario')}/{row.get('method')}/seed{row.get('seed')}"


TRAINED_METHODS = {"ippo", "mappo", "mappo_norm"}


def validate(
    protocol_path: str | Path,
    result_path: str | Path,
    meta_path: str | Path,
    run_root: str | Path | None = None,
) -> dict[str, Any]:
    """校验结果；满足全部 DoD 时返回报告，否则抛 ValueError（非零退出）。"""
    protocol = load_protocol(Path(protocol_path))
    expected = protocol.expand_runs()
    expected_keys = {spec.key() for spec in expected}
    expected_steps = {spec.key(): spec.train_steps for spec in expected}

    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    exp_name = str(result.get("config", {}).get("name", protocol.name))
    result_keys = [
        f"{exp_name}/{_run_key(r)}" for r in result.get("runs", [])
    ]
    problems: list[str] = []

    # 1) run 数量与协议展开集合一致（不重不漏）
    if len(result_keys) != len(expected_keys):
        problems.append(
            f"run 数量不一致: 结果 {len(result_keys)} vs 协议 {len(expected_keys)}"
        )
    if set(result_keys) != expected_keys:
        missing = sorted(expected_keys - set(result_keys))
        extra = sorted(set(result_keys) - expected_keys)
        if missing:
            problems.append(f"结果缺少 run: {missing}")
        if extra:
            problems.append(f"结果含协议外 run: {extra}")
    if len(result_keys) != len(set(result_keys)):
        problems.append("结果 JSON 含重复 run")

    # 2) 结果协议哈希与当前协议一致
    sha = protocol.sha256()
    if result.get("protocol_sha256") != sha:
        problems.append(
            f"结果协议哈希不一致: {str(result.get('protocol_sha256'))[:12]}… vs {sha[:12]}…"
        )

    # 3) run_meta 完整且协议哈希一致
    meta_file = Path(meta_path)
    if not meta_file.exists():
        raise ValueError(f"run_meta 缺失: {meta_file}")
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"run_meta 非法 JSON: {meta_file}: {exc}") from exc
    problems.extend(f"run_meta: {p}" for p in validate_run_meta(meta))
    if isinstance(meta.get("protocol"), dict) and meta["protocol"].get("sha256") != sha:
        problems.append("run_meta 协议哈希与当前协议不一致")

    # 4) 每个 run 目录：progress 状态 done、步数=预算、协议哈希一致
    root = Path(run_root) if run_root is not None else Path(protocol.out_root)
    for spec in expected:
        run_dir = root / "runs" / spec.exp / spec.scenario / spec.method / f"seed{spec.seed}"
        progress = run_dir / "progress.json"
        if not progress.exists():
            problems.append(f"run 目录缺失或不完整: {spec.key()}（缺 progress.json）")
            continue
        try:
            prog = json.loads(progress.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            problems.append(f"{spec.key()} progress.json 非法: {exc}")
            continue
        if prog.get("status") != STATUS_DONE:
            problems.append(f"{spec.key()} 状态为 {prog.get('status')}，非 done")
        steps = prog.get("done_steps")
        # 基线方法（random/rule）无训练循环，done_steps=0 属正常
        if spec.method in TRAINED_METHODS and steps != expected_steps[spec.key()]:
            problems.append(
                f"{spec.key()} 训练步数 {steps} 与协议预算 {expected_steps[spec.key()]} 不一致"
            )
        if prog.get("protocol_sha256") not in (None, "", sha):
            problems.append(f"{spec.key()} progress 协议哈希不一致")

    if problems:
        raise ValueError("结果完整性校验失败:\n  - " + "\n  - ".join(problems))
    return {
        "ok": True,
        "run_count": len(result_keys),
        "protocol_sha256": sha,
        "problems": [],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="结果完整性与协议一致性校验（stats-002）")
    parser.add_argument("protocol", help="协议 YAML 路径")
    parser.add_argument("result", help="结果 JSON 路径")
    parser.add_argument("meta", help="run_meta JSON 路径")
    parser.add_argument("--run-root", default="", help="run 目录根（默认协议 out_root）")
    args = parser.parse_args(argv)
    try:
        report = validate(
            args.protocol, args.result, args.meta, args.run_root or None
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"校验失败: {exc}")
        return 1
    print(
        f"校验通过: {report['run_count']} 个 run, "
        f"协议哈希 {report['protocol_sha256'][:12]}…"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
