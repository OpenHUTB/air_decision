from __future__ import annotations

import unittest

from quant_experiment import run_episode
from scene_fusion import FusionWeights


class QuantExperimentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.weights = FusionWeights(
            w_consistency=0.6,
            w_comm=0.25,
            w_energy=0.15,
            energy_per_meter=0.005,
        )

    def test_proposed_uses_less_communication_than_periodic(self) -> None:
        proposed = run_episode(
            "proposed",
            seed=7,
            weights=self.weights,
            max_steps=10,
        )
        periodic = run_episode(
            "periodic_full",
            seed=7,
            weights=self.weights,
            max_steps=10,
        )
        self.assertLess(int(proposed["bytes"]), int(periodic["bytes"]))

    def test_central_llm_calls_more_than_proposed(self) -> None:
        proposed = run_episode(
            "proposed",
            seed=11,
            weights=self.weights,
            max_steps=10,
        )
        central = run_episode(
            "central_llm",
            seed=11,
            weights=self.weights,
            max_steps=10,
        )
        self.assertLessEqual(
            int(proposed["llm_calls"]),
            int(central["llm_calls"]),
        )


if __name__ == "__main__":
    unittest.main()
