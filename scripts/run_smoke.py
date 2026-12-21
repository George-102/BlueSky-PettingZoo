"""端到端冒烟：协议校验 → 训练 → checkpoint → 中断续训 → 评估 → 汇总与 run_meta 校验。

用法：
  uv run python scripts/run_smoke.py                 # 默认工作目录 results/smoke（fake 引擎，不依赖 GPU）
  uv run python scripts/run_smoke.py --in-process    # 不做子进程隔离（调试用，更快）
  uv run python scripts/run_smoke.py --work-dir /tmp/x

退出码 0 表示全部通过并打印 SMOKE_OK。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.evaluation.run_meta import require_run_meta
from bluesky_pettingzoo.experiment import runner
from bluesky_pettingzoo.experiment.run_store import RUN_FILES, ProgressRecord

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "experiments" / "protocols" / "smoke.yaml"
DEFAULT_WORK_DIR = ROOT / "results" / "smoke"
INTERRUPT_ENV = "BPZ_INTERRUPT_AFTER_ROLLOUTS"
DETERMINISTIC_KEYS = ("episode_return", "task_completion_rate", "collision_count", "los_count")


def _step(msg: str) -> None:
    print(f"[smoke] {msg}", flush=True)


def run_smoke(protocol_path: Path, work_dir: Path, *, in_process: bool = False) -> dict[str, Any]:
    """执行 6 步冒烟链路；任何一步不满足即抛 AssertionError / 原异常。"""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    isolated = not in_process

    # 1) 协议校验
    protocol = load_protocol(protocol_path)
    sha = protocol.sha256()
    assert protocol.engine == "fake", "冒烟协议必须使用 fake 引擎"
    assert protocol.formal is False, "冒烟协议不得声明 formal: true"
    _step(
        f"1/6 协议校验通过 name={protocol.name} sha256={sha[:12]}… "
        f"runs={len(protocol.expand_runs())}"
    )

    # 2) 完整运行（rule + ippo）：run 目录齐备、全部 done、run_meta 完整
    out = work_dir / "smoke.json"
    meta = work_dir / "smoke_run_meta.json"
    payload = runner.run_protocol(
        protocol, out_path=out, meta_path=meta, run_root=work_dir, isolated=isolated, log=None
    )
    assert len(payload["runs"]) == len(protocol.expand_runs())
    for spec in protocol.expand_runs():
        run_dir = spec.run_dir(work_dir)
        missing = [name for name in RUN_FILES if not (run_dir / name).exists()]
        assert not missing, f"{spec.key()} 缺少文件: {missing}"
        prog = ProgressRecord.load(run_dir / "progress.json")
        assert prog is not None and prog.status == "done", f"{spec.key()} 未达到 done"
    require_run_meta(meta)
    _step(
        f"2/6 完整运行通过：{len(payload['runs'])} 个 run 均 done，"
        "run 目录 6 文件齐备，run_meta 校验通过"
    )

    # 3) 中断：第一个 rollout 落盘 checkpoint 后强制中断（ippo）
    resume_root = work_dir / "resume"
    resume_out = resume_root / "smoke.json"
    resume_meta = resume_root / "smoke_run_meta.json"
    os.environ[INTERRUPT_ENV] = "1"
    interrupted = False
    try:
        runner.run_protocol(
            protocol, methods=["ippo"], out_path=resume_out, meta_path=resume_meta,
            run_root=resume_root, isolated=isolated, log=None,
        )
    except (Exception, KeyboardInterrupt):
        interrupted = True
    finally:
        os.environ.pop(INTERRUPT_ENV, None)
    assert interrupted, "中断步骤未按预期触发"
    ippo_spec = next(r for r in protocol.expand_runs() if r.method == "ippo")
    ippo_dir = ippo_spec.run_dir(resume_root)
    prog = ProgressRecord.load(ippo_dir / "progress.json")
    assert prog is not None and prog.status in ("failed", "abandoned"), (
        f"中断后状态异常: {prog.status if prog is not None else None}"
    )
    assert 0 < prog.done_steps < ippo_spec.train_steps, f"中断点异常: done_steps={prog.done_steps}"
    assert (ippo_dir / "checkpoint.pt").exists(), "中断后 checkpoint 未落盘"
    assert not (ippo_dir / "eval.json").exists(), "中断后不应产出 eval.json"
    _step(
        f"3/6 中断模拟通过：status={prog.status} done_steps={prog.done_steps} "
        "checkpoint 已落盘，未产出 eval.json"
    )

    # 4) 续训
    resumed = runner.run_protocol(
        protocol, methods=["ippo"], out_path=resume_out, meta_path=resume_meta,
        run_root=resume_root, isolated=isolated, resume=True, log=None,
    )
    prog2 = ProgressRecord.load(ippo_dir / "progress.json")
    assert prog2 is not None
    assert prog2.status == "done" and prog2.attempts == 2, (
        f"续训后状态异常: status={prog2.status} attempts={prog2.attempts}"
    )
    assert prog2.done_steps == ippo_spec.train_steps
    _step(f"4/6 断点续训通过：status=done done_steps={prog2.done_steps} attempts={prog2.attempts}")

    # 5) 续训结果与不中断运行一致（确定性指标 + 训练历史）
    full_ippo = next(r for r in payload["runs"] if r["method"] == "ippo")
    resumed_ippo = resumed["runs"][0]
    for key in DETERMINISTIC_KEYS:
        assert full_ippo["metrics"][key] == resumed_ippo["metrics"][key], (
            f"续训与完整运行指标不一致: {key}"
        )
    full_hist = full_ippo["training_history"]
    resumed_hist = resumed_ippo["training_history"]
    assert len(full_hist) == len(resumed_hist) > 0
    for a, b in zip(full_hist, resumed_hist, strict=True):
        for key in a:
            assert abs(a[key] - b[key]) < 1e-9, f"训练历史不一致: {key} {a[key]} vs {b[key]}"
    _step("5/6 续训一致性通过：训练历史与确定性评估指标逐位一致")

    # 6) 汇总与元数据
    saved = json.loads(resume_out.read_text(encoding="utf-8"))
    assert saved["protocol_sha256"] == sha
    require_run_meta(resume_meta)
    _step(f"6/6 汇总与 run_meta 校验通过：{resume_out}")
    _step("SMOKE_OK")
    return {
        "payload": payload,
        "resumed": resumed,
        "work_dir": str(work_dir),
        "protocol_sha256": sha,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="端到端冒烟（fake 引擎，不依赖 GPU）")
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--in-process", action="store_true", help="不做子进程隔离（调试用，更快）")
    args = parser.parse_args(argv)
    run_smoke(Path(args.protocol), Path(args.work_dir), in_process=args.in_process)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
