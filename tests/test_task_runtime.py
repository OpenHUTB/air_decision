from __future__ import annotations

import unittest

from models import AgentState
from task_runtime import build_rescue_targets, normalize_ground_position


class TaskRuntimeTest(unittest.TestCase):
    def test_ground_position_is_relative_to_ground_start(self) -> None:
        result = normalize_ground_position(
            global_position=[-72.0, 24.0, 0.0],
            start_position=[-70.0, 20.0, 0.0],
        )

        self.assertEqual(result, [-2.0, 4.0, 0.0])

    def test_rescue_targets_keep_uav_altitude(self) -> None:
        states = {
            "SimpleFlight": AgentState(
                "uav_a", "uav", [0.0, 0.0, -25.0], 100.0
            ),
            "SimpleFlight2": AgentState(
                "uav_b", "uav", [5.0, 1.0, -29.0], 100.0
            ),
        }

        targets = build_rescue_targets(states)

        self.assertEqual(targets["SimpleFlight"], [20.0, 10.0, -25.0])
        self.assertEqual(targets["SimpleFlight2"], [-5.0, 21.0, -29.0])


if __name__ == "__main__":
    unittest.main()
