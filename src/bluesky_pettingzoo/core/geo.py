"""局部平面坐标与 WGS84 经纬度的相互投影（等距圆柱近似）。

以场景空域中心 (ref_lat, ref_lon) 为原点：x 向东，y 向北，单位 m。
"""
from __future__ import annotations

import math

EARTH_RADIUS_M = 6_371_000.0


def latlon_to_local(
    lat: float, lon: float, ref_lat: float, ref_lon: float
) -> tuple[float, float]:
    dlat = math.radians(lat - ref_lat)
    dlon = math.radians(lon - ref_lon)
    x = dlon * math.cos(math.radians(ref_lat)) * EARTH_RADIUS_M
    y = dlat * EARTH_RADIUS_M
    return x, y


def local_to_latlon(
    x: float, y: float, ref_lat: float, ref_lon: float
) -> tuple[float, float]:
    lat = ref_lat + math.degrees(y / EARTH_RADIUS_M)
    lon = ref_lon + math.degrees(x / (EARTH_RADIUS_M * math.cos(math.radians(ref_lat))))
    return lat, lon


def wrap_deg(angle: float) -> float:
    """将角度归一化到 [0, 360)。"""
    return angle % 360.0


def wrap_180(angle: float) -> float:
    """将角度差归一化到 [-180, 180)。"""
    return (angle + 180.0) % 360.0 - 180.0


def bearing_deg(dx: float, dy: float) -> float:
    """由局部坐标位移 (东, 北) 求方位角（北为 0，顺时针）。"""
    return math.degrees(math.atan2(dx, dy)) % 360.0
