"""架构边界守卫：除适配层外禁止 import bluesky；单位换算集中在适配层。"""
from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "bluesky_pettingzoo"


def test_only_adapter_imports_bluesky() -> None:
    offenders = []
    for path in SRC.rglob("*.py"):
        if "bluesky_adapter" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            if re.match(r"^(?:import|from)\s+bluesky(?:\.|\s|$)", stripped):
                offenders.append(f"{path.relative_to(SRC)}: {stripped}")
    assert offenders == [], offenders


def test_unit_conversion_only_in_adapter() -> None:
    offenders = []
    for path in SRC.rglob("*.py"):
        if "bluesky_adapter" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        if "0.3048" in text or "0.514444" in text or "1852.0" in text:
            offenders.append(str(path.relative_to(SRC)))
    assert offenders == [], offenders
