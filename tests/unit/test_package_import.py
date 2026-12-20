"""包导入与基础约定测试。"""
from __future__ import annotations

import bluesky_pettingzoo


def test_package_version() -> None:
    assert bluesky_pettingzoo.__version__ == "0.1.0"
