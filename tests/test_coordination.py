from __future__ import annotations

import unittest

from coordination import consistency_before_after, execute_role_changes
from models import AgentState


class CoordinationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.states = {
            "SimpleFlight": AgentState(
                "SimpleFlight", "uav", [0.0, 0.0, -20.0], 90.0
            ),
            "SimpleFlight2": AgentState(
                "SimpleFlight2", "uav", [10.0, 0.0, -20.0], 80.0
            ),
            "ugv_1": AgentState(
                "ugv_1", "ugv", [0.0, 10.0, 0.0], 100.0
            ),
        }
        self.search_targets = {
            "SimpleFlight": [20.0, 10.0, -20.0],
            "SimpleFlight2": [-5.0, 21.0, -20.0],
        }

    def test_relay_moves_between_other_uav_and_ground_vehicle(self) -> None:
        plans = execute_role_changes(
            states=self.states,
            role_changes=[
                {"agent": "SimpleFlight2", "new_role": "relay"}
            ],
            search_targets=self.search_targets,
            confirm_target=[5.0, 5.0, 0.0],
            base=[0.0, 0.0, -20.0],
        )

        self.assertEqual(plans["SimpleFlight2"].role, "relay")
        self.assertEqual(plans["SimpleFlight2"].target, [0.0, 5.0, -10.0])
        self.assertEqual(plans["SimpleFlight"].role, "search")
        self.assertEqual(
            plans["SimpleFlight"].target,
            self.search_targets["SimpleFlight"],
        )

    def test_negotiated_joint_intent_reduces_consistency_loss(self) -> None:
        plans = execute_role_changes(
            states=self.states,
            role_changes=[
                {"agent": "SimpleFlight2", "new_role": "relay"}
            ],
            search_targets=self.search_targets,
            confirm_target=[5.0, 5.0, 0.0],
            base=[0.0, 0.0, -20.0],
        )

        before, after, hard_before, hard_after = consistency_before_after(
            states=self.states,
            plans=plans,
            search_targets=self.search_targets,
            joint_target=(20.0, 10.0, -20.0),
            plan_id="joint_rescue_1",
        )

        self.assertAlmostEqual(before, 0.7)
        self.assertAlmostEqual(after, 0.0)
        self.assertFalse(hard_before)
        self.assertFalse(hard_after)

    def test_rejects_two_relay_drones(self) -> None:
        with self.assertRaisesRegex(ValueError, "at most one relay"):
            execute_role_changes(
                states=self.states,
                role_changes=[
                    {"agent": "SimpleFlight", "new_role": "relay"},
                    {"agent": "SimpleFlight2", "new_role": "relay"},
                ],
                search_targets=self.search_targets,
                confirm_target=[5.0, 5.0, 0.0],
                base=[0.0, 0.0, -20.0],
            )

    def test_rejects_relay_for_ground_vehicle(self) -> None:
        with self.assertRaisesRegex(ValueError, "relay is UAV-only"):
            execute_role_changes(
                states=self.states,
                role_changes=[
                    {"agent": "ugv_1", "new_role": "relay"}
                ],
                search_targets=self.search_targets,
                confirm_target=[5.0, 5.0, 0.0],
                base=[0.0, 0.0, -20.0],
            )


if __name__ == "__main__":
    unittest.main()
