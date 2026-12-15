from __future__ import annotations

import unittest

from models import AgentState, LinkState
from scene_fusion import (
    FusionWeights,
    agent_scene_feature,
    build_scene_context,
    check_hard_constraints,
    estimate_energy,
    normalize_comm,
    score_decision,
)


class SceneFusionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.weights = FusionWeights()
        self.states = {
            "SimpleFlight": AgentState(
                "SimpleFlight", "uav", [0.0, 0.0, -20.0], 90.0
            ),
            "ugv_1": AgentState(
                "ugv_1", "ugv", [30.0, 0.0, 0.0], 50.0
            ),
        }
        self.roles = {"SimpleFlight": "search", "ugv_1": "confirm"}
        self.targets = {
            "SimpleFlight": [30.0, 40.0, -20.0],
            "ugv_1": [30.0, 0.0, 0.0],
        }

    def test_score_decision_rewards_consistency_and_penalizes_cost(self) -> None:
        good = score_decision(0.7, 165.0, 0.1, self.weights)
        worse = score_decision(0.1, 1650.0, 2.0, self.weights)
        self.assertGreater(good, worse)

    def test_score_decision_penalizes_bad_link(self) -> None:
        good_link = score_decision(0.7, 165.0, 0.1, self.weights, link_cost=0.01)
        bad_link = score_decision(0.7, 165.0, 0.1, self.weights, link_cost=0.8)
        self.assertGreater(good_link, bad_link)

    def test_agent_feature_is_numeric(self) -> None:
        feature = agent_scene_feature(
            self.states["SimpleFlight"],
            "search",
            self.targets["SimpleFlight"],
            LinkState("A2G", True, 20.0, 0.05),
        )
        self.assertIn("distance_to_target", feature)
        self.assertIn("battery", feature)
        self.assertEqual(feature["link_los"], 1.0)

    def test_build_scene_context_serializable_shape(self) -> None:
        context = build_scene_context(
            self.states,
            self.roles,
            self.targets,
            {
                ("SimpleFlight", "ugv_1"): LinkState("A2G", False, 50.0, 0.2)
            },
        )
        self.assertIn("SimpleFlight", context["agents"])
        self.assertEqual(
            context["links"]["SimpleFlight->ugv_1"]["loss_prob"],
            0.2,
        )

    def test_hard_constraints_reject_low_battery(self) -> None:
        states = {
            "SimpleFlight": AgentState(
                "SimpleFlight", "uav", [0.0, 0.0, -20.0], 10.0
            )
        }
        violations = check_hard_constraints(
            states,
            {"SimpleFlight": "search"},
            self.weights,
        )
        self.assertTrue(any("battery" in item for item in violations))

    def test_energy_and_comm_normalization(self) -> None:
        energy = estimate_energy(
            self.states["SimpleFlight"],
            [0.0, 0.0, 0.0],
            self.weights,
        )
        self.assertAlmostEqual(energy, 0.2, places=3)
        self.assertAlmostEqual(
            normalize_comm(330.0, self.weights),
            2.0,
            places=3,
        )


if __name__ == "__main__":
    unittest.main()
