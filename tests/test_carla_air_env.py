from __future__ import annotations

import unittest

from carla_air_env import CarlaAirWorld


class CarlaAirEnvTest(unittest.TestCase):
    def test_wait_for_arrival_signature(self) -> None:
        self.assertTrue(hasattr(CarlaAirWorld, "wait_for_arrival"))
        self.assertTrue(hasattr(CarlaAirWorld, "return_to_start"))


if __name__ == "__main__":
    unittest.main()
