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
    payload = {
        "config_snapshot": meta.config_snapshot,
        "engine_version": meta.engine_version,
        "platform_version": meta.platform_version,
        "git_commit": meta.git_commit,
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
