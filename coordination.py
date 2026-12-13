from __future__ import annotations

from dataclasses import dataclass

from decision import build_intent, consistency_loss
from models import AgentState


@dataclass(frozen=True)
class RolePlan:
    role: str
    target: list[float]


ALLOWED_ROLES = {"search", "relay", "confirm", "return"}


def _midpoint(a: list[float], b: list[float]) -> list[float]:
    return [
        round((a[index] + b[index]) / 2.0, 2)
        for index in range(3)
    ]


def execute_role_changes(
    states: dict[str, AgentState],
    role_changes: list[dict[str, str]],
    search_targets: dict[str, list[float]],
    confirm_target: list[float],
    base: list[float],
) -> dict[str, RolePlan]:
    """把大模型角色建议转换为每个智能体的真实任务目标。"""
    roles = {
        name: "search"
        for name, state in states.items()
        if state.kind == "uav"
    }
    for change in role_changes:
        agent = change["agent"]
        role = change["new_role"]
        if role not in ALLOWED_ROLES:
            raise ValueError(f"unsupported role: {role}")
        if agent not in states:
            raise ValueError(f"unknown agent: {agent}")
        if role == "relay" and states[agent].kind != "uav":
            raise ValueError("relay is UAV-only")
        roles[agent] = role

    relay_agents = [
        name for name, role in roles.items() if role == "relay"
    ]
    if len(relay_agents) > 1:
        raise ValueError("at most one relay drone is allowed")

    plans: dict[str, RolePlan] = {}
    ground = states["ugv_1"].position
    for name, state in states.items():
        role = roles.get(
            name,
            "search" if state.kind == "uav" else "confirm",
        )
        if role == "search":
            target = search_targets.get(name, state.position)
        elif role == "relay":
            other_uav = next(
                item.position
                for item in states.values()
                if item.kind == "uav" and item.agent_id != name
            )
            target = _midpoint(other_uav, ground)
        elif role == "confirm":
            target = confirm_target
        else:
            target = base
        plans[name] = RolePlan(role, list(target))
    return plans


def consistency_before_after(
    states: dict[str, AgentState],
    plans: dict[str, RolePlan],
    search_targets: dict[str, list[float]],
    joint_target: tuple[float, float, float],
    plan_id: str,
) -> tuple[float, float, bool, bool]:
    """比较协商前独立搜索意图与协商后联合任务意图的损失。"""
    a = states["SimpleFlight"]
    b = states["SimpleFlight2"]
    before_a = build_intent(
        a,
        tuple(search_targets["SimpleFlight"]),
        "search",
        f"search_{a.agent_id}",
    )
    before_b = build_intent(
        b,
        tuple(search_targets["SimpleFlight2"]),
        "search",
        f"search_{b.agent_id}",
    )
    before, hard_before = consistency_loss(before_a, before_b)

    after_a = build_intent(
        a,
        joint_target,
        plans["SimpleFlight"].role,
        plan_id,
    )
    after_b = build_intent(
        b,
        joint_target,
        plans["SimpleFlight2"].role,
        plan_id,
    )
    after, hard_after = consistency_loss(after_a, after_b)
    return before, after, hard_before, hard_after
