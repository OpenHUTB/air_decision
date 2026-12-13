from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MethodResult:
    actions: dict[str, list[float]]
    roles: dict[str, str]
    messages: int
    bytes_sent: int
    llm_calls: int


class MockNegotiator:
    def __init__(self):
        self.calls = 0

    def negotiate(self, context):
        self.calls += 1
        return {"role_changes": [{"agent": "SimpleFlight", "new_role": "relay"}]}


def decide(method, states, targets, roles, loss, hard_violation, negotiator):
    calls = 0
    messages = 1
    new_roles = dict(roles)

    if method == "central_llm":
        negotiator.negotiate({})
        calls = 1
    elif method == "proposed":
        if roles.get("SimpleFlight") == "relay":
            messages = 0
        else:
            negotiator.negotiate({})
            calls = 1
            new_roles["SimpleFlight"] = "relay"
    if method == "fixed_threshold" and loss <= 0.5:
        messages = 0

    bytes_sent = messages * 165
    actions = {
        name: [
            targets[name][0] - states[name][0],
            targets[name][1] - states[name][1],
            targets[name][2] - states[name][2],
        ]
        for name in targets
    }
    return MethodResult(actions, new_roles, messages, bytes_sent, calls)
