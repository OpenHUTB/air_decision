from __future__ import annotations

import os
import time
import unittest

from carla_air_env import CarlaAirWorld


@unittest.skipUnless(
    os.environ.get("RUN_CARLA_INTEGRATION") == "1",
    "set RUN_CARLA_INTEGRATION=1 with CarlaAir running",
)
class GroundMotionTest(unittest.TestCase):
    def test_ground_vehicle_moves_after_autopilot_enable(self) -> None:
        world = CarlaAirWorld(
            drone_names=("SimpleFlight", "SimpleFlight2"),
        )
        world.connect()
        world.spawn_test_vehicle()
        try:
            start = world.vehicle_state().position
            world.enable_ground_autopilot()
            for _ in range(40):
                time.sleep(0.1)
                if world.ground_moved(start, threshold=1.0):
                    break
            self.assertTrue(
                world.ground_moved(start, threshold=1.0),
                f"vehicle did not move from {start}",
            )
        finally:
            world.destroy_test_vehicle()


if __name__ == "__main__":
    unittest.main()
