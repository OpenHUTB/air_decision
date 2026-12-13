from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import numpy as np

from mappo import MAPPOActors, MAPPOCritic, MAPPOUpdate, load_mappo, save_mappo


class MAPPONetworkTest(unittest.TestCase):
    def test_actors_and_critic_shapes(self) -> None:
        actors = MAPPOActors(9, 3, 64, seed=0)
        critic = MAPPOCritic(18, 64, seed=0)
        obs_a = np.zeros(9, dtype=np.float32)
        obs_b = np.zeros(9, dtype=np.float32)

        action_a, action_b, log_prob_a, log_prob_b, _ = actors.sample(
            obs_a,
            obs_b,
        )
        value = critic.value(obs_a, obs_b)

        self.assertEqual(action_a.shape, (3,))
        self.assertEqual(action_b.shape, (3,))
        self.assertTrue(np.all(action_a >= -4.0))
        self.assertTrue(np.all(action_a <= 4.0))
        self.assertIsInstance(log_prob_a, float)
        self.assertIsInstance(log_prob_b, float)
        self.assertEqual(value.shape, ())


class MAPPOUpdateTest(unittest.TestCase):
    def test_update_returns_metrics(self) -> None:
        actors = MAPPOActors(9, 3, 64, seed=0)
        critic = MAPPOCritic(18, 64, seed=0)
        updater = MAPPOUpdate(actors, critic, lr=3e-4, clip=0.2)
        batch = {
            "obs_a": np.zeros((4, 9), dtype=np.float32),
            "obs_b": np.zeros((4, 9), dtype=np.float32),
            "action_a": np.zeros((4, 3), dtype=np.float32),
            "action_b": np.zeros((4, 3), dtype=np.float32),
            "old_log_prob_a": np.zeros(4, dtype=np.float32),
            "old_log_prob_b": np.zeros(4, dtype=np.float32),
            "advantage": np.zeros(4, dtype=np.float32),
            "returns": np.zeros(4, dtype=np.float32),
        }

        metrics = updater.update(batch)

        self.assertIn("policy_loss", metrics)
        self.assertIn("value_loss", metrics)


class MAPPOSaveLoadTest(unittest.TestCase):
    def test_save_load_round_trip(self) -> None:
        actors = MAPPOActors(9, 3, 64, seed=0)
        critic = MAPPOCritic(18, 64, seed=0)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mappo_0.npz"
            save_mappo(actors, critic, path)
            actors2 = MAPPOActors(9, 3, 64, seed=1)
            critic2 = MAPPOCritic(18, 64, seed=1)
            load_mappo(actors2, critic2, path)

            np.testing.assert_allclose(
                actors2.actor_a.w1,
                actors.actor_a.w1,
            )


if __name__ == "__main__":
    unittest.main()
