from __future__ import annotations

from methods import decide
from metrics import summarize
from models import AgentState


ROLE_CODE = {
    "search": 1.0,
    "relay": 0.5,
    "confirm": 0.0,
    "return": -1.0,
}


def _observation(state, target, role):
    return [
        target[0] - state[0],
        target[1] - state[1],
        target[2] - state[2],
        1.0,
        ROLE_CODE[role],
        1.0,
        0.0,
        0.0,
        0.0,
    ]


class ExperimentRunner:
    def __init__(self, env, ppo_policy, negotiator):
        self.env = env
        self.ppo_policy = ppo_policy
        self.negotiator = negotiator

    def run(self, method, seed, episodes):
        records = []
        for _ in range(episodes):
            states = self.env.reset(seed)
            totals = {"messages": 0, "bytes": 0, "llm_calls": 0, "D": 0.0}
            steps = 0
            success = False
            roles = {"SimpleFlight": "search", "SimpleFlight2": "search"}
            while steps < 200:
                targets = {
                    "SimpleFlight": [10.0, 0.0, 0.0],
                    "SimpleFlight2": [0.0, 10.0, 0.0],
                }
                result = decide(
                    method,
                    states,
                    targets,
                    roles,
                    loss=0.7,
                    hard_violation=False,
                    negotiator=self.negotiator,
                )
                actions = {}
                for name in ("SimpleFlight", "SimpleFlight2"):
                    observation = _observation(
                        states[name],
                        targets[name],
                        result.roles[name],
                    )
                    agent = AgentState(name, "uav", states[name], 100.0)
                    output = self.ppo_policy.act(
                        {"agent": agent, "target": targets[name], "observation": observation}
                    )
                    actions[name] = [
                        output.target[i] - states[name][i] for i in range(3)
                    ]

                states, _, done, info = self.env.step(actions)
                steps += 1
                totals["messages"] += result.messages
                totals["bytes"] += result.bytes_sent
                totals["llm_calls"] += result.llm_calls
                totals["D"] += 0.0 if result.roles["SimpleFlight"] == "relay" else 0.7
                success = info.get("success", False)
                roles = result.roles
                if done:
                    break

            records.append(
                {
                    "success": success,
                    "D": totals["D"] / max(steps, 1),
                    "messages": totals["messages"],
                    "bytes": totals["bytes"],
                    "llm_calls": totals["llm_calls"],
                }
            )
        return records
