from __future__ import annotations

import numpy as np


class MockDroneEnv:
    observation_dim = 9
    action_dim = 3

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.position = self.rng.uniform(-10.0, 10.0, size=3)
        self.target = self.rng.uniform(-20.0, 20.0, size=3)
        self.velocity = np.zeros(3)
        self.battery = 100.0
        self.step_count = 0
        return self._obs()

    def _obs(self):
        dx, dy, dz = self.target - self.position
        return np.array(
            [
                dx,
                dy,
                dz,
                self.battery / 100.0,
                1.0,
                1.0,
                self.velocity[0] / 4.0,
                self.velocity[1] / 4.0,
                self.velocity[2] / 4.0,
            ],
            dtype=np.float32,
        )

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -4.0, 4.0)
        prev_distance = float(np.linalg.norm(self.target - self.position))
        self.velocity = action / 0.5
        self.position = self.position + action
        self.battery -= 0.2
        self.step_count += 1
        distance = float(np.linalg.norm(self.target - self.position))
        reward = prev_distance - distance
        if self.battery < 25.0:
            reward -= 1.0
        done = distance < 2.0 or self.battery < 5.0 or self.step_count >= 200
        if distance < 2.0:
            reward += 10.0
        return self._obs(), reward, done, {"distance": distance}
