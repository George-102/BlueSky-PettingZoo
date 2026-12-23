"""长跑稳健性与资源守护（train-008）。

三道守护，全部为可选（默认关闭，不改变既有 run 行为）：

1. 步数上限 ``max_steps`` 与墙钟超时 ``max_wall_seconds``：在 rollout 边界检查，
   超限抛 :class:`ResourceLimitError`，由 runner 把 run 标记为 failed 并保留现场；
2. 内存采样 ``memory_sample_every``：每 N 个 rollout 采样一次进程 RSS，
   追加到 run 目录的 ``resource.json``，用于观察长跑内存随步数的趋势；
3. ``run.log`` 轮转 ``log_max_bytes`` / ``log_backups``：超过阈值后轮转为
   ``run.1.log`` 等，避免单个日志文件随长跑无限增长。

RSS 采样跨平台：Windows 走 ctypes/psapi，Linux 读 /proc，其余平台返回 0
（守护把 0 视为“未知”，不因此熔断）。不引入 psutil 依赖。
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from bluesky_pettingzoo.experiment.run_store import atomic_write_json


class ResourceLimitError(RuntimeError):
    """资源守护触发：步数上限或墙钟超时。"""

    def __init__(self, reason: str, detail: dict[str, Any] | None = None) -> None:
        self.reason = str(reason)
        self.detail = dict(detail or {})
        super().__init__(
            f"资源守护触发: {self.reason} "
            f"(done_steps={self.detail.get('done_steps')}, elapsed={self.detail.get('elapsed')})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {"reason": self.reason, "detail": self.detail}


@dataclass(frozen=True)
class RunLimits:
    """单 run 的资源守护阈值；0 表示关闭该项。"""

    max_steps: int = 0
    max_wall_seconds: float = 0.0
    memory_sample_every: int = 0
    log_max_bytes: int = 0
    log_backups: int = 2

    def __post_init__(self) -> None:
        if self.max_steps < 0:
            raise ValueError(f"max_steps 必须 >= 0，得到 {self.max_steps}")
        if self.max_wall_seconds < 0:
            raise ValueError(
                f"max_wall_seconds 必须 >= 0，得到 {self.max_wall_seconds}"
            )
        if self.memory_sample_every < 0:
            raise ValueError(
                f"memory_sample_every 必须 >= 0，得到 {self.memory_sample_every}"
            )
        if self.log_max_bytes < 0:
            raise ValueError(f"log_max_bytes 必须 >= 0，得到 {self.log_max_bytes}")
        if self.log_backups < 0:
            raise ValueError(f"log_backups 必须 >= 0，得到 {self.log_backups}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "max_wall_seconds": self.max_wall_seconds,
            "memory_sample_every": self.memory_sample_every,
            "log_max_bytes": self.log_max_bytes,
            "log_backups": self.log_backups,
        }


def _rss_bytes_windows() -> int:
    """Windows：通过 psapi.GetProcessMemoryInfo 读当前进程工作集。"""
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    windows_ctypes = cast(Any, ctypes)
    psapi = windows_ctypes.WinDLL("psapi")
    kernel32 = windows_ctypes.WinDLL("kernel32")
    # 必须显式声明签名：默认 restype=c_int 会把 64 位进程句柄截断为 -1，
    # 导致 GetProcessMemoryInfo 静默失败、采样恒为 0。
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    ok = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    if not ok:
        raise OSError("GetProcessMemoryInfo 失败")
    return int(counters.WorkingSetSize)


def _rss_bytes_linux() -> int:
    """Linux：/proc/self/statm 第二列为常驻页数；页大小缺失时按 4096 回退。"""
    text = Path("/proc/self/statm").read_text(encoding="utf-8")
    pages = int(text.split()[1])
    sysconf = getattr(os, "sysconf", None)
    page_size = int(sysconf("SC_PAGE_SIZE")) if sysconf is not None else 4096
    return pages * page_size


def process_rss_bytes() -> int:
    """当前进程常驻内存（字节）；平台不支持或读取失败时返回 0（表示未知）。"""
    try:
        if sys.platform == "win32":
            return _rss_bytes_windows()
        if sys.platform.startswith("linux"):
            return _rss_bytes_linux()
        return 0
    except Exception:
        return 0


class RunGuard:
    """单 run 的资源守护器：守护判定 + 日志轮转 + 内存采样。

    由 runner 在 run 目录创建；每个 rollout 边界调用 :meth:`check` 与
    :meth:`sample_memory`，日志经 :meth:`log` 写入（超阈值自动轮转）。
    """

    def __init__(self, limits: RunLimits, run_dir: str | Path) -> None:
        self.limits = limits
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = self.run_dir / "run.log"
        self._resource_path = self.run_dir / "resource.json"
        self._samples: list[dict[str, Any]] = []
        self._sample_count = 0

    # ------------------------------------------------------------- 守护判定
    def check(self, *, done_steps: int, elapsed: float) -> None:
        """在 rollout 边界检查步数与超时；任一超限抛 :class:`ResourceLimitError`。"""
        detail = {"done_steps": int(done_steps), "elapsed": round(float(elapsed), 3)}
        if self.limits.max_steps and int(done_steps) > self.limits.max_steps:
            raise ResourceLimitError(
                "max_steps",
                {**detail, "limit": self.limits.max_steps, "unit": "env_steps"},
            )
        if (
            self.limits.max_wall_seconds
            and float(elapsed) > self.limits.max_wall_seconds
        ):
            raise ResourceLimitError(
                "max_wall_seconds",
                {**detail, "limit": self.limits.max_wall_seconds, "unit": "seconds"},
            )

    # ------------------------------------------------------------- 日志轮转
    def log(self, message: str) -> None:
        """追加一行带时间戳的日志；超过阈值时把现有日志轮转为 run.N.log。"""
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"{stamp} {message}\n"
        if self.limits.log_max_bytes and self._log_path.exists():
            if self._log_path.stat().st_size + len(line.encode("utf-8")) > self.limits.log_max_bytes:
                self._rotate_log()
        with self._log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def _rotate_log(self) -> None:
        backups = self.limits.log_backups
        if backups <= 0:
            self._log_path.unlink(missing_ok=True)
            return
        oldest = self.run_dir / f"run.{backups}.log"
        oldest.unlink(missing_ok=True)
        for index in range(backups - 1, 0, -1):
            src = self.run_dir / f"run.{index}.log"
            if src.exists():
                src.replace(self.run_dir / f"run.{index + 1}.log")
        if self._log_path.exists():
            self._log_path.replace(self.run_dir / "run.1.log")

    # ------------------------------------------------------------- 内存采样
    def sample_memory(self, *, done_steps: int, elapsed: float) -> None:
        """按 ``memory_sample_every`` 采样 RSS；采样结果原子写入 resource.json。"""
        every = self.limits.memory_sample_every
        if every <= 0:
            return
        if self._sample_count % every != 0:
            self._sample_count += 1
            return
        self._sample_count += 1
        rss = process_rss_bytes()
        self._samples.append(
            {
                "rollout_index": len(self._samples),
                "done_steps": int(done_steps),
                "elapsed": round(float(elapsed), 3),
                "rss_bytes": int(rss),
                "rss_mb": round(rss / (1024 * 1024), 3) if rss else 0.0,
            }
        )
        self.flush_resource()

    def flush_resource(self, *, run_key: str = "") -> None:
        """把已采集的内存样本写入 resource.json（即使无样本也可写元数据）。"""
        payload: dict[str, Any] = {
            "run_key": run_key,
            "limits": self.limits.to_dict(),
            "samples": list(self._samples),
        }
        atomic_write_json(self._resource_path, payload)
