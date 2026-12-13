from __future__ import annotations

from config import ScenarioConfig
from models import AgentState


class MockWorld:
    """不依赖 Carla-Air 的仿真环境，用于验证算法逻辑。"""

    def __init__(self, scenario: ScenarioConfig):
        self.scenario = scenario
        self.agents = {
            s.agent_id: AgentState(s.agent_id, s.kind, list(s.start), s.battery)
            for s in scenario.agents
        }

    def states(self) -> dict[str, AgentState]:
        return {k: AgentState(v.agent_id, v.kind, list(v.position), v.battery) for k, v in self.agents.items()}

    def apply_action(self, agent_id: str, position: list[float]) -> None:
        self.agents[agent_id].position = list(position)
        self.agents[agent_id].battery -= 0.01
