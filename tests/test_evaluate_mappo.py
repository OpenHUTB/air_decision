from __future__ import annotations

import unittest

from evaluate_mappo import build_comparison


class EvaluateMappoTest(unittest.TestCase):
    def test_comparison_has_two_methods(self) -> None:
        report = build_comparison(seeds=[0], episodes=1)
        names = [entry["name"] for entry in report["methods"]]

        self.assertIn("PPO", names)
        self.assertIn("MAPPO", names)


if __name__ == "__main__":
    unittest.main()
