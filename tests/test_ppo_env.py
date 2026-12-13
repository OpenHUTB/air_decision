from __future__ import annotations

import unittest

import numpy as np

from ppo_env import MockDroneEnv


class MockDroneEnvTest(unittest.TestCase):
    def test_reset_and_step_contract(self) -> None:
        env = MockDroneEnv(seed=0)
        obs = env.reset()

        self.assertEqual(obs.shape, (9,))
        next_obs, reward, done, info = env.step(np.zeros(3))

        self.assertEqual(next_obs.shape, (9,))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(done, bool)
        self.assertIsInstance(info, dict)


if __name__ == "__main__":
    unittest.main()
