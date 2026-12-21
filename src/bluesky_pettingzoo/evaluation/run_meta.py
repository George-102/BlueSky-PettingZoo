"""运行元数据：配置快照、依赖版本、代码版本与硬件指纹。"""
from __future__ import annotations

import json
import os
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from bluesky_pettingzoo import __version__
from bluesky_pettingzoo.config.config import EnvConfig
from bluesky_pettingzoo.core.types import RunMeta


def hardware_info(device: str = "cpu") -> dict[str, Any]:
    """硬件指纹：设备、CPU 核数、torch/CUDA 版本与 GPU 型号（无 GPU 时 gpu 为 None）。"""
    info: dict[str, Any] = {"device": device, "cpu_count": os.cpu_count() or 0}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # pragma: no cover - 无 torch 环境
        info["torch"] = "unknown"
        info["cuda"] = None
        info["cuda_available"] = False
        info["gpu"] = None
    return info


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def collect_run_meta(config: EnvConfig | dict | None = None, extra: dict | None = None) -> RunMeta:
    cfg = config if isinstance(config, EnvConfig) else EnvConfig.from_dict(config or {})
    snapshot = cfg.to_dict()
    if extra:
        snapshot["extra"] = extra
    return RunMeta(
        config_snapshot=snapshot,
        engine_version=f"bluesky-simulator=={_pkg_version('bluesky-simulator')}",
        platform_version=f"bluesky-pettingzoo=={__version__} python=={platform.python_version()}",
        git_commit=_git_commit(),
    )


def write_run_meta(meta: RunMeta, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "config_snapshot": meta.config_snapshot,
        "engine_version": meta.engine_version,
        "platform_version": meta.platform_version,
        "git_commit": meta.git_commit,
    }
    for key in ("protocol", "seeds", "shard", "hardware", "overrides"):
        value = getattr(meta, key, None)
        if value is not None:
            payload[key] = value
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


REQUIRED_META_FIELDS: tuple[str, ...] = (
    "config_snapshot",
    "engine_version",
    "platform_version",
    "git_commit",
    "protocol",
    "seeds",
    "shard",
    "hardware",
)


def collect_protocol_meta(
    protocol: Any,
    *,
    device: str | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
    overrides: dict[str, Any] | None = None,
) -> RunMeta:
    """协议驱动实验的 run_meta：协议文件名与哈希、全部种子、shard 与硬件指纹。"""
    device = device or protocol.device
    sha = protocol.sha256()
    hw = hardware_info(device)
    source = protocol.source_path or ""
    meta = collect_run_meta(
        protocol.to_dict(),
        extra={
            "protocol_sha256": sha,
            "hardware": hw,
            "overrides": dict(overrides or {}),
        },
    )
    meta.protocol = {
        "name": protocol.name,
        "file": Path(source).name if source else "",
        "path": source,
        "sha256": sha,
        "engine": protocol.engine,
        "formal": protocol.formal,
    }
    meta.seeds = {
        "train": list(protocol.train_seeds),
        "eval": list(protocol.eval_seeds),
        "train_seed_offset": protocol.train_seed_offset,
        "training_scenario_seeds": sorted(protocol.training_scenario_seeds()),
    }
    meta.shard = {"index": int(shard_index), "count": int(shard_count)}
    meta.hardware = hw
    meta.overrides = dict(overrides or {})
    return meta


def validate_run_meta(payload: Any) -> list[str]:
    """返回 run_meta 的问题列表；空列表表示字段完整。"""
    if not isinstance(payload, dict):
        return ["run_meta 不是 JSON 对象"]
    problems: list[str] = []
    for key in REQUIRED_META_FIELDS:
        value = payload.get(key)
        if value is None or value == "" or value == {}:
            problems.append(f"缺少字段: {key}")
    proto = payload.get("protocol")
    if isinstance(proto, dict):
        for key in ("file", "sha256", "name", "engine"):
            if not proto.get(key):
                problems.append(f"protocol 缺少字段: {key}")
    seeds = payload.get("seeds")
    if isinstance(seeds, dict):
        if not seeds.get("train"):
            problems.append("seeds 缺少字段: train")
        if not seeds.get("eval"):
            problems.append("seeds 缺少字段: eval")
        if "train_seed_offset" not in seeds:
            problems.append("seeds 缺少字段: train_seed_offset")
    hw = payload.get("hardware")
    if isinstance(hw, dict):
        for key in ("device", "cpu_count", "torch", "cuda", "gpu"):
            if key not in hw:
                problems.append(f"hardware 缺少字段: {key}")
    shard = payload.get("shard")
    if isinstance(shard, dict):
        index, count = shard.get("index"), shard.get("count")
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            problems.append("shard.count 必须为正整数")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            problems.append("shard.index 必须为非负整数")
        elif isinstance(count, int) and not isinstance(count, bool) and index >= count:
            problems.append("shard.index 必须小于 shard.count")
    return problems


def require_run_meta(path: str | Path) -> dict[str, Any]:
    """读取并校验 run_meta；缺失、非法 JSON 或字段不全时抛 ValueError。"""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"run_meta 缺失: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"run_meta 不是合法 JSON: {path}: {exc}") from exc
    problems = validate_run_meta(payload)
    if problems:
        raise ValueError(f"run_meta 字段不全（{path}）: " + "; ".join(problems))
    return payload
