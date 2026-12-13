from __future__ import annotations

import unittest

from carla_comparison import CarlaMethodRunner, message_enabled, should_call_llm
from models import AgentState
from policy import PolicyOutput
from run_carla_comparison import build_report


class CarlaComparisonTest(unittest.TestCase):
    def test_proposed_calls_once_and_then_stays_quiet(self) -> None:
        self.assertTrue(
            should_call_llm("proposed", False, 0.7, False)
        )
        self.assertFalse(
            should_call_llm("proposed", True, 0.7, False)
        )
        self.assertFalse(
            message_enabled("proposed", 0.7, True)
        )


class FakeWorld:
    def __init__(self):
        self.moves = []

    def carla_states(self):
        return {
            "SimpleFlight": AgentState("SimpleFlight", "uav", [0.0, 0.0, -20.0], 80.0),
            "SimpleFlight2": AgentState("SimpleFlight2", "uav", [0.0, 0.0, -20.0], 80.0),
            "ugv_1": AgentState("ugv_1", "ugv", [0.0, 0.0, 0.0], 100.0),
        }

    def move_drone(self, name, target, speed):
        self.moves.append((name, target, speed))


class FakePolicy:
    def act(self, observation):
        return PolicyOutput(
            [observation["agent"].position[0] + 1.0, 0.0, -20.0],
            4.0,
            "ppo",
        )


class FakeNegotiator:
    def __init__(self):
        self.calls = 0

    def negotiate(self, context, known_agents):
        self.calls += 1
        return {"role_changes": [{"agent": "SimpleFlight2", "new_role": "relay"}]}


class RunnerTest(unittest.TestCase):
    def test_runner_returns_record(self) -> None:
        runner = CarlaMethodRunner(FakeWorld(), FakePolicy(), FakeNegotiator())

        record = runner.run("proposed", steps=2)

        self.assertEqual(record["llm_calls"], 1)
        self.assertEqual(record["steps"], 2)


class FakeRunner:
    def run(self, method, steps=10):
        return {"llm_calls": 1, "messages": 1, "bytes": 165, "avg_D": 0.0, "steps": steps}


class ReportTest(unittest.TestCase):
    def test_report_contains_four_methods(self) -> None:
        report = build_report(FakeRunner())

        self.assertEqual(len(report["methods"]), 4)


if __name__ == "__main__":
    unittest.main()
