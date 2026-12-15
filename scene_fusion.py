from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from models import AgentState, LinkState


ROLE_CODE = {
    "search": 1.0,
    "relay": 0.5,
    "confirm": 0.0,
    "return": -1.0,
}


@dataclass(frozen=True)
class FusionWeights:
    """场景融合决策的评分权重，均可通过实验标定。"""

    w_consistency: float = 0.5
    w_comm: float = 0.3
    w_energy: float = 0.2
    min_battery: float = 25.0
    bytes_per_message: float = 165.0
    energy_per_meter: float = 0.01


def role_code(role: str) -> float:
    if role not in ROLE_CODE:
        raise ValueError(f"unknown role: {role}")
    return ROLE_CODE[role]


def agent_scene_feature(
    state: AgentState,
    role: str,
    target: list[float],
    link: LinkState | None = None,
) -> dict[str, float]:
    """把单个智能体的状态、角色、任务和链路压缩为结构化数值特征。"""
    distance = math.dist(state.position, target)
    return {
        "distance_to_target": round(distance, 3),
        "battery": round(state.battery, 3),
        "role_code": role_code(role),
        "link_los": float(link.los) if link is not None else 1.0,
        "link_delay_ms": round(link.delay_ms, 3) if link is not None else 0.0,
        "link_loss": round(link.loss_prob, 3) if link is not None else 0.0,
    }


def link_scene_feature(link: LinkState) -> dict[str, float]:
    return {
        "los": float(link.los),
        "delay_ms": round(link.delay_ms, 3),
        "loss_prob": round(link.loss_prob, 3),
    }


def build_scene_context(
    states: dict[str, AgentState],
    roles: dict[str, str],
    targets: dict[str, list[float]],
    links: dict[tuple[str, str], LinkState] | None = None,
) -> dict[str, Any]:
    """构建交给大模型的场景上下文，只保留数值化、可校验的信息。"""
    links = links or {}
    agent_features: dict[str, dict[str, float]] = {}
    for name, state in states.items():
        target = targets.get(name, state.position)
        link = None
        for (left, right), value in links.items():
            if left == name or right == name:
                link = value
                break
        agent_features[name] = agent_scene_feature(
            state,
            roles.get(name, "search"),
            target,
            link,
        )

    link_features: dict[str, dict[str, float]] = {}
    for (left, right), value in sorted(links.items()):
        link_features[f"{left}->{right}"] = link_scene_feature(value)

    return {
        "agents": agent_features,
        "links": link_features,
    }


def normalize_comm(bytes_sent: float, weights: FusionWeights) -> float:
    return bytes_sent / weights.bytes_per_message


def estimate_energy(
    state: AgentState,
    target: list[float],
    weights: FusionWeights,
) -> float:
    return math.dist(state.position, target) * weights.energy_per_meter


def score_decision(
    delta_d: float,
    bytes_sent: float,
    energy_consumed: float,
    weights: FusionWeights,
    link_cost: float = 0.0,
) -> float:
    """决策评分 = 一致性收益 - 通信代价 - 能耗代价。

    delta_d = D_before - D_after，越大越好；通信与能耗按权重折损。
    最终值用于在多个候选角色调整中选出最优方案，也可作为量化指标。
    """
    return (
        weights.w_consistency * delta_d
        - weights.w_comm * normalize_comm(bytes_sent, weights)
        - weights.w_energy * energy_consumed
        - link_cost
    )


def check_hard_constraints(
    states: dict[str, AgentState],
    roles: dict[str, str],
    weights: FusionWeights,
) -> list[str]:
    """返回违反硬约束的原因列表；为空表示安全。"""
    violations: list[str] = []
    for name, state in states.items():
        if state.battery < weights.min_battery:
            violations.append(f"{name} battery below threshold")
        role = roles.get(name)
        if role == "relay" and state.kind != "uav":
            violations.append(f"{name} relay role requires UAV")
    relay_count = sum(1 for role in roles.values() if role == "relay")
    if relay_count > 1:
        violations.append("at most one relay agent")
    return violations

