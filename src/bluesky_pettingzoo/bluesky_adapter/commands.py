"""指令工厂：把平台 SI 目标值转换为 BlueSky 引擎指令参数。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bluesky_pettingzoo.bluesky_adapter.units import UnitConverter


@dataclass
class EngineCommands:
    heading_deg: float
    cas_mps: float
    altitude_cmd_m: float
    vs_mag_mps: float


class CommandFactory:
    """目标航向/速度/垂直速度 -> 引擎侧指令参数（内部 SI）。"""

    def __init__(self, alt_floor: float, alt_ceiling: float) -> None:
        self.alt_floor = float(alt_floor)
        self.alt_ceiling = float(alt_ceiling)

    def build(self, target_hdg: float, target_spd: float, target_vs: float, alt: float) -> EngineCommands:
        from bluesky.tools.aero import vtas2cas

        cas = float(vtas2cas(np.asarray([target_spd], dtype=float), np.asarray([alt], dtype=float))[0])
        if target_vs > 0.05:
            alt_cmd = min(self.alt_ceiling, alt + max(300.0, target_vs * 60.0))
            vs_mag = abs(target_vs)
        elif target_vs < -0.05:
            alt_cmd = max(self.alt_floor, alt - max(300.0, abs(target_vs) * 60.0))
            vs_mag = abs(target_vs)
        else:
            alt_cmd = alt
            vs_mag = 0.0
        return EngineCommands(
            heading_deg=float(target_hdg % 360.0),
            cas_mps=cas,
            altitude_cmd_m=float(alt_cmd),
            vs_mag_mps=float(vs_mag),
        )

    def to_engine_command(self, cmd: EngineCommands) -> dict[str, float]:
        """转换为引擎原生字段（此处仅做单位声明，BlueSky 内部为 SI）。"""
        return {
            "hdg_deg": cmd.heading_deg,
            "cas_kts": UnitConverter.ms_to_kts(cmd.cas_mps),
            "alt_m": cmd.altitude_cmd_m,
            "vs_ftmin": UnitConverter.ms_to_ftmin(cmd.vs_mag_mps),
        }
