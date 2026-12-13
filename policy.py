from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from controller import RuleController
from models import AgentState
from ppo import PPONetwork, load_ppo_weights


@dataclass(frozen=True)
class PolicyOutput:
    target: list[float]
    speed: float
    reason: str


class RuleControlPolicy:
    """可替换为 PPO/MAPPO 的低层控制策略接口。"""

    def __init__(self, base: tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.controller = RuleController(base=base)

    def act(self, observation: dict[str, object]) -> PolicyOutput:
        agent: AgentState = observation["agent"]
        target = list(observation["target"])
        speed = float(observation.get("speed", 4.0))
        decision_dt = float(observation.get("decision_dt", 0.5))
        position = self.controller.action(
            agent,
            target,
            speed,
            decision_dt,
        )
        reason = "return_home" if agent.battery < 25.0 else "track_target"
        return PolicyOutput(position, speed, reason)


class PPOControlPolicy:
    def __init__(self, network: PPONetwork, speed: float = 4.0):
        self.network = network
        self.speed = speed

    def act(self, observation: dict[str, object]) -> PolicyOutput:
        agent: AgentState = observation["agent"]
        obs = np.asarray(observation["observation"], dtype=np.float32)
        action, _, _ = self.network.sample(obs)
        target = [
            round(agent.position[index] + float(action[index]), 2)
            for index in range(3)
        ]
        return PolicyOutput(target, self.speed, "ppo")


def compute_step_reward(
    prev_distance: float,
    curr_distance: float,
    los: bool,
    battery: float,
    hard_violation: bool,
) -> float:
    reward = round(prev_distance - curr_distance, 4)
    if not los:
        reward -= 0.5
    if battery < 25.0:
        reward -= 1.0
    if hard_violation:
        reward -= 10.0
    return round(reward, 4)


def make_policy(kind: str, weights_path: str | None = None) -> object:
    if kind == "rule":
        return RuleControlPolicy()
    if kind == "ppo":
        if weights_path is None:
            raise ValueError("ppo policy requires weights_path")
        network = PPONetwork(9, 3, 64, seed=0)
        load_ppo_weights(network, weights_path)
        return PPOControlPolicy(network)
    if kind == "mappo":
        raise NotImplementedError("mappo is not implemented yet")
    raise ValueError(f"unsupported policy: {kind}")
