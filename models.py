from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AgentState:
    agent_id: str
    kind: str
    position: list[float]
    battery: float


@dataclass
class Intent:
    agent_id: str
    goal: str
    constraints: dict[str, float]
    belief: dict[str, object]
    role: str
    commitment: str
    preference: str


@dataclass
class Message:
    src: str
    dst: str
    time: float
    payload: dict[str, object]
    size_bytes: int = 0


@dataclass
class LinkState:
    link_type: str
    los: bool
    delay_ms: float
    loss_prob: float
