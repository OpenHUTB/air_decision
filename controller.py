from __future__ import annotations

import math

from models import AgentState


class RuleController:
    """沿直线朝目标移动的简单控制器，并执行低电量返航。"""

    def __init__(self, base: tuple[float, float, float]):
        self.base = list(base)

    def action(self, agent: AgentState, target: list[float], speed: float, dt: float) -> list[float]:
        if agent.battery < 25.0:
            goal = self.base
        else:
            goal = target
        dx = goal[0] - agent.position[0]
        dy = goal[1] - agent.position[1]
        dz = goal[2] - agent.position[2]
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if norm < 1e-6:
            return agent.position
        step = min(speed * dt, norm)
        return [
            agent.position[0] + dx / norm * step,
            agent.position[1] + dy / norm * step,
            agent.position[2] + dz / norm * step,
        ]
