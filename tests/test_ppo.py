from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import numpy as np

from ppo import (
    PPONetwork,
    PPOTrainer,
    compute_gae,
    compute_gradients,
    load_ppo_weights,
    loss_value,
    save_ppo_weights,
)


class PPONetworkTest(unittest.TestCase):
    def test_forward_shapes_and_action_bounds(self) -> None:
        net = PPONetwork(
            observation_dim=9,
            action_dim=3,
            hidden_dim=64,
            seed=0,
        )
        obs = np.zeros(9, dtype=np.float32)

        mu, log_std, value = net.forward(obs)
        action, log_prob, sampled_value = net.sample(obs)

        self.assertEqual(mu.shape, (3,))
        self.assertEqual(log_std.shape, (3,))
        self.assertIsInstance(value, float)
        self.assertEqual(action.shape, (3,))
        self.assertTrue(np.all(action >= -4.0))
        self.assertTrue(np.all(action <= 4.0))
        self.assertIsInstance(log_prob, float)


class GaeTest(unittest.TestCase):
    def test_gae_returns_advantages_with_expected_shape(self) -> None:
        rewards = np.array([1.0, 0.0, -1.0])
        values = np.array([0.0, 0.0, 0.0])
        dones = np.array([False, False, True])

        advantages, returns = compute_gae(
            rewards,
            values,
            dones,
            gamma=0.99,
            lam=0.95,
        )

        self.assertEqual(advantages.shape, (3,))
        self.assertEqual(returns.shape, (3,))

    def test_trainer_updates_without_error_and_reports_loss(self) -> None:
        net = PPONetwork(9, 3, 64, seed=0)
        trainer = PPOTrainer(net, lr=3e-4, clip=0.2)
        batch = {
            "obs": np.zeros((32, 9), dtype=np.float32),
            "action": np.zeros((32, 3), dtype=np.float32),
            "old_log_prob": np.zeros(32, dtype=np.float32),
            "advantage": np.zeros(32, dtype=np.float32),
            "returns": np.zeros(32, dtype=np.float32),
        }

        metrics = trainer.update(batch)

        self.assertIn("policy_loss", metrics)
        self.assertIn("value_loss", metrics)


class GradientTest(unittest.TestCase):
    def test_analytic_gradients_match_numerical(self) -> None:
        net = PPONetwork(3, 2, 3, seed=0)
        rng = np.random.default_rng(1)
        obs = rng.normal(size=(2, 3)).astype(np.float32)
        action = rng.uniform(-3.0, 3.0, size=(2, 2)).astype(np.float32)
        old_log_prob = rng.normal(size=(2,)).astype(np.float32)
        advantage = rng.normal(size=(2,)).astype(np.float32)
        returns = rng.normal(size=(2,)).astype(np.float32)

        analytic = compute_gradients(
            net,
            obs,
            action,
            old_log_prob,
            advantage,
            returns,
        )

        eps = 1e-5
        parameter_map = {
            "w1": net.w1,
            "b1": net.b1,
            "w2": net.w2,
            "b2": net.b2,
            "wv": net.wv,
            "bv": net.bv,
            "log_std": net.log_std,
        }
        for name, parameter in parameter_map.items():
            numerical = np.zeros_like(parameter)
            flat = parameter.ravel()
            for index in range(flat.size):
                flat[index] += eps
                loss_plus = loss_value(
                    net,
                    obs,
                    action,
                    old_log_prob,
                    advantage,
                    returns,
                )
                flat[index] -= 2.0 * eps
                loss_minus = loss_value(
                    net,
                    obs,
                    action,
                    old_log_prob,
                    advantage,
                    returns,
                )
                flat[index] += eps
                numerical.ravel()[index] = (loss_plus - loss_minus) / (2.0 * eps)
            np.testing.assert_allclose(
                analytic[name],
                numerical,
                rtol=1e-3,
                atol=1e-4,
            )


class SaveLoadTest(unittest.TestCase):
    def test_weights_round_trip(self) -> None:
        net = PPONetwork(9, 3, 64, seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ppo_weights.npz"
            save_ppo_weights(net, path)
            loaded = PPONetwork(9, 3, 64, seed=1)
            load_ppo_weights(loaded, path)

            np.testing.assert_allclose(loaded.w1, net.w1)


if __name__ == "__main__":
    unittest.main()
