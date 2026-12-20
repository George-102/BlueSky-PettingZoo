"""单位换算：全项目唯一的单位换算点（航空单位 <-> 国际单位制）。"""
from __future__ import annotations

FT_M = 0.3048
KTS_MS = 0.514444
NM_M = 1852.0


class UnitConverter:
    @staticmethod
    def ft_to_m(value: float) -> float:
        return value * FT_M

    @staticmethod
    def m_to_ft(value: float) -> float:
        return value / FT_M

    @staticmethod
    def kts_to_ms(value: float) -> float:
        return value * KTS_MS

    @staticmethod
    def ms_to_kts(value: float) -> float:
        return value / KTS_MS

    @staticmethod
    def ftmin_to_ms(value: float) -> float:
        return value * FT_M / 60.0

    @staticmethod
    def ms_to_ftmin(value: float) -> float:
        return value * 60.0 / FT_M

    @staticmethod
    def nm_to_m(value: float) -> float:
        return value * NM_M

    @staticmethod
    def m_to_nm(value: float) -> float:
        return value / NM_M
