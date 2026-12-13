from __future__ import annotations

import unittest

from models import AgentState
from policy import (
    PPOControlPolicy,
    RuleControlPolicy,
    compute_step_reward,
    make_policy,
)
from ppo import PPONetwork


class PolicyTest(unittest.TestCase):
    def test_rule_policy_moves_toward_target(self) -> None:
        policy = RuleControlPolicy(base=(0.0, 0.0, -20.0))
        agent = AgentState("SimpleFlight", "uav", [0.0, 0.0, -20.0], 80.0)

        output = policy.act(
            {
                "agent": agent,
                "target": [20.0, 0.0, -20.0],
                "speed": 2.0,
                "decision_dt": 0.5,
            }
        )

        self.assertEqual(output.target, [1.0, 0.0, -20.0])
        self.assertEqual(output.reason, "track_target")

    def test_rule_policy_returns_home_on_low_battery(self) -> None:
        policy = RuleControlPolicy(base=(0.0, 0.0, -20.0))
        agent = AgentState("SimpleFlight", "uav", [10.0, 0.0, -20.0], 10.0)

        output = policy.act(
            {
                "agent": agent,
                "target": [20.0, 0.0, -20.0],
                "speed": 2.0,
                "decision_dt": 0.5,
            }
        )

        self.assertEqual(output.reason, "return_home")
        self.assertLess(output.target[0], agent.position[0])

    def test_reward_rewards_progress_and_penalizes_nlos(self) -> None:
        self.assertEqual(
            compute_step_reward(
                prev_distance=10.0,
                curr_distance=9.0,
                los=True,
                battery=80.0,
                hard_violation=False,
            ),
            1.0,
        )
        self.assertEqual(
            compute_step_reward(
                prev_distance=10.0,
                curr_distance=9.0,
                los=False,
                battery=80.0,
                hard_violation=False,
            ),
            0.5,
        )

    def test_make_policy_rejects_ppo_before_training(self) -> None:
        self.assertIsInstance(make_policy("rule"), RuleControlPolicy)
        with self.assertRaises(NotImplementedError):
            make_policy("mappo")


class PPOControlPolicyTest(unittest.TestCase):
    def test_ppo_policy_uses_network_action(self) -> None:
        network = PPONetwork(9, 3, 64, seed=0)
        policy = PPOControlPolicy(network)
        agent = AgentState("SimpleFlight", "uav", [0.0, 0.0, -20.0], 80.0)
        output = policy.act(
            {
                "agent": agent,
                "target": [10.0, 0.0, -20.0],
                "observation": [0.0] * 9,
            }
        )

        self.assertEqual(output.reason, "ppo")
        self.assertEqual(len(output.target), 3)


if __name__ == "__main__":
    unittest.main()
