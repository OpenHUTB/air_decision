from __future__ import annotations

import unittest

from experiment_runner import ExperimentRunner, summarize
from methods import MockNegotiator
from mock_multi_env import MockMultiEnv
from policy import PPOControlPolicy
from ppo import PPONetwork
from run_comparison import build_report


class MockMultiEnvTest(unittest.TestCase):
    def test_reset_and_step_contract(self) -> None:
        env = MockMultiEnv(seed=0)
        states = env.reset()

        self.assertEqual(
            set(states),
            {"SimpleFlight", "SimpleFlight2", "ugv_1"},
        )
        next_states, rewards, done, info = env.step(
            {
                "SimpleFlight": [1.0, 0.0, 0.0],
                "SimpleFlight2": [0.0, 1.0, 0.0],
            }
        )

        self.assertEqual(
            set(next_states),
            {"SimpleFlight", "SimpleFlight2", "ugv_1"},
        )
        self.assertIsInstance(done, bool)
        self.assertIsInstance(info, dict)


class MetricsTest(unittest.TestCase):
    def test_summarize_counts_success_and_calls(self) -> None:
        records = [
            {
                "success": True,
                "D": 0.2,
                "messages": 3,
                "bytes": 495,
                "llm_calls": 1,
            },
            {
                "success": False,
                "D": 0.7,
                "messages": 5,
                "bytes": 825,
                "llm_calls": 0,
            },
        ]

        summary = summarize(records)

        self.assertEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["avg_llm_calls"], 0.5)


class RunnerTest(unittest.TestCase):
    def test_runner_returns_records(self) -> None:
        network = PPONetwork(9, 3, 64, seed=0)
        runner = ExperimentRunner(
            MockMultiEnv(seed=0),
            PPOControlPolicy(network),
            MockNegotiator(),
        )

        records = runner.run("proposed", seed=0, episodes=1)

        self.assertEqual(len(records), 1)
        self.assertIn("success", records[0])
        self.assertIn("llm_calls", records[0])


class ComparisonReportTest(unittest.TestCase):
    def test_report_contains_four_methods(self) -> None:
        network = PPONetwork(9, 3, 64, seed=0)
        report = build_report(
            PPOControlPolicy(network),
            seeds=[0],
            episodes=1,
        )

        self.assertEqual(len(report["methods"]), 4)
        self.assertIn("summary", report["methods"][0])


if __name__ == "__main__":
    unittest.main()
