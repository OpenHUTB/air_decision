from __future__ import annotations

import json
import re
import urllib.request
from typing import Any, Callable

from config import LLMConfig
from models import AgentState, Intent, Message


def parse_role_changes(
    raw: str,
    known_agents: set[str],
) -> dict[str, Any]:
    """解析并校验大模型返回的角色调整，拒绝未知智能体。"""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("LLM response does not contain a JSON object")
    data = json.loads(match.group(0))
    changes = data.get("role_changes")
    if not isinstance(changes, list):
        raise ValueError("role_changes must be a list")
    for change in changes:
        agent = change.get("agent")
        if agent not in known_agents:
            raise ValueError(f"unknown agent: {agent}")
        if "new_role" not in change:
            raise ValueError("new_role is required")
    return data


def build_intent(
    agent: AgentState,
    target: tuple[float, float, float],
    role: str = "search",
    plan_id: str = "rescue_plan",
) -> Intent:
    return Intent(
        agent_id=agent.agent_id,
        goal=f"search_target_{target}",
        constraints={"min_battery": 25.0, "max_time": 120.0},
        belief={"target_pos": list(target), "link": "los"},
        role=role,
        commitment=plan_id,
        preference="time",
    )


def compress_intent(intent: Intent, changed_fields: set[str]) -> Message:
    payload = {
        "agent": intent.agent_id,
        "goal": intent.goal if "goal" in changed_fields else None,
        "commitment": intent.commitment if "commitment" in changed_fields else None,
        "belief": intent.belief if "belief" in changed_fields else None,
    }
    payload = {k: v for k, v in payload.items() if v is not None}
    return Message(intent.agent_id, "others", 0.0, payload, size_bytes=len(json.dumps(payload)))


def consistency_loss(a: Intent, b: Intent) -> tuple[float, bool]:
    hard_violation = False
    goal = 0.0 if a.goal == b.goal else 1.0
    constraint = 0.0
    for key in set(a.constraints) | set(b.constraints):
        if a.constraints.get(key) != b.constraints.get(key):
            constraint += 1.0
            hard_violation = True
    commitment = 0.0 if a.commitment == b.commitment else 1.0

    pa = a.belief.get("target_pos")
    pb = b.belief.get("target_pos")
    belief = 0.0 if pa == pb else 1.0

    d = 0.4 * goal + 0.3 * constraint + 0.2 * commitment + 0.1 * belief
    return d, hard_violation


def should_trigger(gain: float, risk: float, cost: float, weight: float, safety: bool) -> bool:
    if safety:
        return True
    return gain + weight * risk > cost


class LLMNegotiator:
    """触发后的角色协商器，默认使用可替换的桩实现。"""

    def __init__(self, config: LLMConfig):
        self.config = config

    def build_prompt(self, context: dict[str, Any]) -> str:
        return (
            "你是空地多智能体任务的协商器。根据下列信息输出 JSON，"
            "仅包含 role_changes 字段，不要输出其他内容。\n"
            + json.dumps(context, ensure_ascii=False)
        )

    def call_llm(self, prompt: str) -> str:
        # 真实实现替换为本地或 API 调用，temperature 固定为 0。
        # 桩实现返回一个默认角色调整，便于在 Mock 模式下跑通流程。
        return '{"role_changes": [{"agent": "uav_a", "new_role": "relay"}]}'

    def negotiate(self, context: dict[str, Any]) -> dict[str, Any]:
        raw = self.call_llm(self.build_prompt(context))
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            return {}
        data = json.loads(match.group(0))
        return data


class OllamaNegotiator:
    """调用本机 Ollama，并把输出限制为可校验的角色调整 JSON。"""

    def __init__(
        self,
        config: LLMConfig,
        base_url: str = "http://127.0.0.1:11434",
        transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        allowed_roles: set[str] | None = None,
    ):
        self.config = config
        self.base_url = base_url.rstrip("/")
        self.transport = transport or self._post_json
        self.allowed_roles = allowed_roles or {"search", "relay", "confirm", "return"}

    @staticmethod
    def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.loads(response.read().decode("utf-8"))

    def build_prompt(
        self,
        context: dict[str, Any],
        known_agents: set[str],
    ) -> str:
        return (
            "你是空地异构多智能体系统的协商器。"
            "目标是在不违反安全约束的前提下调整角色，提高意图一致性。"
            "只能使用这些智能体名称："
            + ", ".join(sorted(known_agents))
            + "。只输出 JSON 对象，格式必须是 "
            + '{"role_changes":[{"agent":"名称","new_role":"'
            + "|".join(sorted(self.allowed_roles))
            + '"}]}。'
            "输入："
            + json.dumps(context, ensure_ascii=False)
        )

    def call_llm(self, prompt: str, known_agents: set[str]) -> str:
        role_schema = {
            "type": "object",
            "properties": {
                "role_changes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "agent": {
                                "type": "string",
                                "enum": sorted(known_agents),
                            },
                            "new_role": {
                                "type": "string",
                                "enum": sorted(self.allowed_roles),
                            },
                        },
                        "required": ["agent", "new_role"],
                    },
                }
            },
            "required": ["role_changes"],
        }
        payload = {
            "model": self.config.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "输出必须是一个可解析的 JSON 对象。"
                        "agent 只能取这些值："
                        + ", ".join(sorted(known_agents))
                        + "。"
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "format": role_schema,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "seed": 42,
                "num_predict": 256,
            },
        }
        response = self.transport(
            f"{self.base_url}/api/chat",
            payload,
        )
        return response["message"]["content"]

    def negotiate(
        self,
        context: dict[str, Any],
        known_agents: set[str],
    ) -> dict[str, Any]:
        prompt = self.build_prompt(context, known_agents)
        last_error: ValueError | None = None
        for _ in range(max(1, self.config.max_retries)):
            corrective = (
                ""
                if last_error is None
                else (
                    "\n上一轮输出未通过校验："
                    + str(last_error)
                    + "。请只使用规定的智能体名称重新输出。"
                )
            )
            raw = self.call_llm(prompt + corrective, known_agents)
            try:
                return parse_role_changes(raw, known_agents)
            except ValueError as exc:
                last_error = exc
        raise ValueError(f"LLM output failed validation: {last_error}")
