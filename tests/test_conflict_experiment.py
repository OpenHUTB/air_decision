from __future__ import annotations

import unittest

from conflict_experiment import run_comparison, run_episode
from scene_fusion import FusionWeights


class ConflictExperimentTest(unittest.TestCase):
    def setUp(self):
        self.weights = FusionWeights(
            w_consistency=0.7,
            w_comm=0.2,
            w_energy=0.1,
            energy_per_meter=0.001,
        )

    def test_proposed_uses_less_communication_than_periodic(self):
        proposed = run_episode("proposed", seed=7, weights=self.weights, max_steps=10)
        periodic = run_episode("periodic_full", seed=7, weights=self.weights, max_steps=10)
        self.assertLess(int(proposed["bytes"]), int(periodic["bytes"]))

    def test_central_calls_more_than_proposed(self):
        proposed = run_episode("proposed", seed=11, weights=self.weights, max_steps=10)
        central = run_episode("central_llm", seed=11, weights=self.weights, max_steps=10)
        self.assertLessEqual(int(proposed["llm_calls"]), int(central["llm_calls"]))

    def test_report_contains_four_methods_and_agents(self):
        report = run_comparison(seeds=[0], episodes_per_seed=1, weights=self.weights)
        self.assertEqual(report["agents"], 4)
        self.assertEqual(len(report["methods"]), 4)

    def test_ground_vehicle_does_not_terminate_episode_immediately(self):
        episode = run_episode("proposed", seed=0, weights=self.weights, max_steps=5)
        self.assertGreater(int(episode["steps"]), 1)

    def test_proposed_records_relay_agent(self):
        episode = run_episode("proposed", seed=3, weights=self.weights, max_steps=10)
        self.assertIn(episode["relay_agent"], {"uav_a", "uav_b", "uav_c", None})
        self.assertIsNotNone(episode["relay_agent"])


if __name__ == "__main__":
    unittest.main()
