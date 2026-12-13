from __future__ import annotations

import unittest

from decision import build_intent
from models import AgentState


class IntentRoleTest(unittest.TestCase):
    def test_build_intent_stores_role_and_shared_plan(self) -> None:
        state = AgentState("SimpleFlight", "uav", [0.0, 0.0, -20.0], 80.0)

        intent = build_intent(
            state,
            (30.0, 20.0, -20.0),
            role="relay",
            plan_id="joint_rescue_1",
        )

        self.assertEqual(intent.role, "relay")
        self.assertEqual(intent.commitment, "joint_rescue_1")


if __name__ == "__main__":
    unittest.main()
