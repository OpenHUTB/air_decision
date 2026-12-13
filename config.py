from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LinkParams:
    bandwidth_mbps: float
    delay_ms: tuple[float, float]
    loss_base: float
    loss_nlos: float


@dataclass
class AgentSpec:
    agent_id: str
    kind: str  # uav or ugv
    start: tuple[float, float, float]
    battery: float = 100.0


@dataclass
class ScenarioConfig:
    dt: float = 0.1
    decision_dt: float = 0.5
    max_steps: int = 1000
    agents: list[AgentSpec] = field(default_factory=list)
    targets: list[tuple[float, float, float]] = field(default_factory=list)
    no_fly: list[tuple[float, float, float, float, float, float]] = field(default_factory=list)
    obstacles: list[tuple[float, float, float, float, float, float]] = field(default_factory=list)
    links: dict[str, LinkParams] = field(default_factory=dict)


@dataclass
class LLMConfig:
    model: str = "qwen2.5:7b-instruct-q4_K_M"
    temperature: float = 0.0
    max_retries: int = 3


def default_scenario() -> ScenarioConfig:
    links = {
        "A2A": LinkParams(20.0, (5.0, 10.0), 0.01, 0.05),
        "A2G": LinkParams(5.0, (20.0, 50.0), 0.05, 0.20),
        "G2G": LinkParams(20.0, (5.0, 20.0), 0.005, 0.01),
    }
    agents = [
        AgentSpec("uav_a", "uav", (0.0, 0.0, 30.0)),
        AgentSpec("uav_b", "uav", (60.0, 10.0, 30.0)),
        AgentSpec("ugv_1", "ugv", (0.0, 0.0, 0.0)),
    ]
    targets = [(30.0, 20.0, 0.0), (50.0, 40.0, 0.0), (70.0, 10.0, 0.0)]
    obstacles = [(28.0, 18.0, 0.0, 34.0, 24.0, 40.0)]
    no_fly = [(70.0, 50.0, 0.0, 80.0, 60.0, 50.0)]
    return ScenarioConfig(
        agents=agents,
        targets=targets,
        no_fly=no_fly,
        obstacles=obstacles,
        links=links,
    )
