from __future__ import annotations

import unittest

from carla_quant_experiment import run_quant, summarize


class CarlaQuantExperimentTest(unittest.TestCase):
    def test_summarize_averages_records(self) -> None:
        records = [
            {
                "steps": 10,
                "avg_D": 0.0,
                "llm_calls": 1,
                "messages": 1,
                "bytes": 165,
                "avg_energy": 0.5,
                "relay_link_loss": 0.05,
            },
            {
                "steps": 20,
                "avg_D": 0.0,
                "llm_calls": 1,
                "messages": 1,
                "bytes": 165,
                "avg_energy": 0.7,
                "relay_link_loss": 0.1,
            },
        ]
        summary = summarize(records)
        self.assertEqual(summary["samples"], 2)
        self.assertAlmostEqual(summary["avg_steps"], 15.0)
        self.assertAlmostEqual(summary["avg_relay_link_loss"], 0.075)

    def test_run_quant_returns_four_methods(self) -> None:
        class FakeRunner:
            def run(self, method, steps=10, weights=None, scenario=None):
                return {
                    "steps": steps,
                    "avg_D": 0.0,
                    "llm_calls": 1,
                    "messages": 1,
                    "bytes": 165,
                    "avg_energy": 0.5,
                    "relay_link_loss": 0.05,
                }

        report = run_quant(FakeRunner(), seeds=[0], steps=10)
        self.assertEqual(len(report["methods"]), 4)
        self.assertTrue(
            all(row["samples"] == 1 for row in report["methods"])
        )


if __name__ == "__main__":
    unittest.main()
