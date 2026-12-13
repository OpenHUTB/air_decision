from __future__ import annotations

import unittest
from types import SimpleNamespace

from geometry import ned_to_carla, ray_cast_los


class GeometryTest(unittest.TestCase):
    def test_ned_to_carla_uses_town10_offsets(self) -> None:
        result = ned_to_carla([10.0, 20.0, -5.0])

        self.assertAlmostEqual(result[0], -162.2)
        self.assertAlmostEqual(result[1], 203.86)
        self.assertAlmostEqual(result[2], 32.45)

    def test_ray_cast_los_ignores_points_near_endpoints(self) -> None:
        def fake_cast_ray(start, end):
            return [
                SimpleNamespace(
                    location=SimpleNamespace(x=0.0, y=0.0, z=0.0)
                ),
                SimpleNamespace(
                    location=SimpleNamespace(x=2.0, y=0.0, z=0.0)
                ),
            ]

        self.assertTrue(
            ray_cast_los(
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                fake_cast_ray,
                epsilon=0.5,
            )
        )

    def test_ray_cast_los_detects_midpoint_block(self) -> None:
        def fake_cast_ray(start, end):
            return [
                SimpleNamespace(
                    location=SimpleNamespace(x=0.0, y=0.0, z=0.0)
                ),
                SimpleNamespace(
                    location=SimpleNamespace(x=5.0, y=0.0, z=0.0)
                ),
                SimpleNamespace(
                    location=SimpleNamespace(x=10.0, y=0.0, z=0.0)
                ),
            ]

        self.assertFalse(
            ray_cast_los(
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                fake_cast_ray,
                epsilon=0.5,
            )
        )


if __name__ == "__main__":
    unittest.main()
