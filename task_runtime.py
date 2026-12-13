from __future__ import annotations

from models import AgentState


def normalize_ground_position(
    global_position: list[float],
    start_position: list[float],
) -> list[float]:
    """把地面车全局坐标转换为以初始位置为原点的任务坐标。"""
    return [
        round(global_position[index] - start_position[index], 2)
        for index in range(3)
    ]


def build_rescue_targets(
    states: dict[str, AgentState],
) -> dict[str, list[float]]:
    """根据无人机当前位置生成两路搜救目标，保持当前飞行高度。"""
    uav_a = states["SimpleFlight"].position
    uav_b = states["SimpleFlight2"].position
    return {
        "SimpleFlight": [
            round(uav_a[0] + 20.0, 2),
            round(uav_a[1] + 10.0, 2),
            uav_a[2],
        ],
        "SimpleFlight2": [
            round(uav_b[0] - 10.0, 2),
            round(uav_b[1] + 20.0, 2),
            uav_b[2],
        ],
    }
