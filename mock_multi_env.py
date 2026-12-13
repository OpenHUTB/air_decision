from __future__ import annotations

import numpy as np


class MockMultiEnv:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.reset(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.positions = {
            "SimpleFlight": self.rng.uniform(-5.0, 5.0, size=3),
            "SimpleFlight2": self.rng.uniform(-5.0, 5.0, size=3),
            "ugv_1": np.zeros(3),
        }
        self.targets = {
            "SimpleFlight": np.array([10.0, 0.0, 0.0]),
            "SimpleFlight2": np.array([0.0, 10.0, 0.0]),
        }
        self.prev_distance = {
            name: float(np.linalg.norm(self.positions[name] - target))
            for name, target in self.targets.items()
        }
        self.battery = {"SimpleFlight": 100.0, "SimpleFlight2": 100.0}
        self.step_count = 0
        return self._states()

    def _states(self):
        return {name: list(pos) for name, pos in self.positions.items()}

    def step(self, actions):
        prev = {
            name: float(np.linalg.norm(self.positions[name] - target))
            for name, target in self.targets.items()
        }
        for name in ("SimpleFlight", "SimpleFlight2"):
            action = np.clip(np.asarray(actions[name], dtype=np.float32), -4.0, 4.0)
            self.positions[name] = self.positions[name] + action
            self.battery[name] -= 0.2
        self.step_count += 1
        distances = {
            name: float(np.linalg.norm(self.positions[name] - target))
            for name, target in self.targets.items()
        }
        success = min(distances.values()) < 2.0
        rewards = {
            name: prev[name] - distances[name] + (10.0 if distances[name] < 2.0 else 0.0)
            for name in ("SimpleFlight", "SimpleFlight2")
        }
        done = (
            success
            or self.step_count >= 200
            or min(self.battery.values()) < 5.0
        )
        return (
            self._states(),
            rewards,
            done,
            {"success": success, "distance": distances},
        )
