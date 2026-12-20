"""引擎生命周期：单进程单实例约束与 BlueSky 全局状态清理。"""
from __future__ import annotations

from typing import Any


class EngineLifecycle:
    """同一进程内只允许一个活动 BlueSkyAdapter 实例。"""

    _active_owner: Any = None

    def __init__(self) -> None:
        self._initialized = False
        self._instance_ref: Any = None

    def ensure_initialized(self, owner: Any = None) -> None:
        if EngineLifecycle._active_owner is not None and EngineLifecycle._active_owner is not owner:
            raise RuntimeError(
                "BlueSky 为进程级全局单例：同一进程只允许一个活动的 BlueSkyAdapter 实例；"
                "并行请使用多进程（每进程一个实例）。"
            )
        import bluesky as bs

        if bs.traf is None or bs.sim is None:
            bs.init(mode="sim", detached=True)
        EngineLifecycle._active_owner = owner
        self._initialized = True
        self._instance_ref = bs

    def teardown(self, owner: Any = None) -> None:
        if EngineLifecycle._active_owner is owner:
            EngineLifecycle._active_owner = None
        self._initialized = False
        self._instance_ref = None

    def is_initialized(self) -> bool:
        return self._initialized
