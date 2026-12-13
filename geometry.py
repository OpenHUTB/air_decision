from __future__ import annotations

import math
from typing import Callable


def ned_to_carla(position: list[float]) -> list[float]:
    """Town10HD 上 AirSim NED 转 CARLA 世界坐标。"""
    return [
        round(position[0] - 172.20, 2),
        round(position[1] + 183.86, 2),
        round(-position[2] + 27.45, 2),
    ]


def ray_cast_los(
    src: list[float],
    dst: list[float],
    cast_ray_fn: Callable[[list[float], list[float]], list[object]],
    epsilon: float = 0.5,
) -> bool:
    """若射线中点不存在任何命中点，则两点之间为视距。"""
    points = cast_ray_fn(src, dst)
    total = math.dist(src, dst)
    for point in points:
        location = point.location
        distance = math.dist(
            src,
            [location.x, location.y, location.z],
        )
        if epsilon < distance < total - epsilon:
            return False
    return True
