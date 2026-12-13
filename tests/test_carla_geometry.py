from __future__ import annotations

import os
import unittest

from carla_air_env import CarlaAirWorld


@unittest.skipUnless(
    os.environ.get("RUN_CARLA_INTEGRATION") == "1",
    "set RUN_CARLA_INTEGRATION=1 with CarlaAir running",
)
class CarlaGeometryIntegrationTest(unittest.TestCase):
    def test_carla_states_and_clear_vertical_ray(self) -> None:
        world = CarlaAirWorld(
            drone_names=("SimpleFlight", "SimpleFlight2"),
        )
        world.connect()
        world.spawn_test_vehicle()
        try:
            states = world.carla_states()
            ground = world.vehicle_state().position
            spawn = world.world.get_map().get_spawn_points()[0].location
            open_air = [spawn.x, spawn.y, spawn.z]

            self.assertEqual(states["ugv_1"].position, ground)
            self.assertTrue(
                world.make_los_provider()(
                    open_air,
                    [open_air[0], open_air[1], open_air[2] + 25.0],
                )
            )
        finally:
            world.destroy_test_vehicle()


if __name__ == "__main__":
    unittest.main()
