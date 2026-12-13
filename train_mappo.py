from __future__ import annotations

from pathlib import Path

import numpy as np

from mappo import MAPPOActors, MAPPOCritic, MAPPOUpdate, save_mappo
from mock_multi_env import MockMultiEnv
from ppo import compute_gae


TARGETS = {
    "SimpleFlight": [10.0, 0.0, 0.0],
    "SimpleFlight2": [0.0, 10.0, 0.0],
}


def _observation(state, target):
    return [
        target[0] - state[0],
        target[1] - state[1],
        target[2] - state[2],
        1.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
    ]


def main():
    actors = MAPPOActors(9, 3, 64, seed=0)
    critic = MAPPOCritic(18, 64, seed=0)
    updater = MAPPOUpdate(actors, critic, lr=3e-4, clip=0.2)
    env = MockMultiEnv(seed=0)
    rng = np.random.default_rng(0)

    for episode in range(200):
        states = env.reset()
        obs_a = []
        obs_b = []
        action_a = []
        action_b = []
        log_prob_a = []
        log_prob_b = []
        rewards = []
        values = []
        dones = []
        for _ in range(200):
            oa = np.asarray(_observation(states["SimpleFlight"], TARGETS["SimpleFlight"]), dtype=np.float32)
            ob = np.asarray(_observation(states["SimpleFlight2"], TARGETS["SimpleFlight2"]), dtype=np.float32)
            aa, ab, lpa, lpb, _ = actors.sample(oa, ob)
            next_states, step_rewards, done, _ = env.step(
                {"SimpleFlight": aa, "SimpleFlight2": ab}
            )
            obs_a.append(oa)
            obs_b.append(ob)
            action_a.append(aa)
            action_b.append(ab)
            log_prob_a.append(lpa)
            log_prob_b.append(lpb)
            rewards.append(step_rewards["SimpleFlight"] + step_rewards["SimpleFlight2"])
            values.append(float(critic.value(oa, ob)))
            dones.append(done)
            states = next_states
            if done:
                break

        rewards_arr = np.asarray(rewards, dtype=np.float32)
        values_arr = np.asarray(values, dtype=np.float32)
        dones_arr = np.asarray(dones, dtype=bool)
        advantages, returns = compute_gae(
            rewards_arr,
            values_arr,
            dones_arr,
            gamma=0.99,
            lam=0.95,
        )
        batch = {
            "obs_a": np.asarray(obs_a, dtype=np.float32),
            "obs_b": np.asarray(obs_b, dtype=np.float32),
            "action_a": np.asarray(action_a, dtype=np.float32),
            "action_b": np.asarray(action_b, dtype=np.float32),
            "old_log_prob_a": np.asarray(log_prob_a, dtype=np.float32),
            "old_log_prob_b": np.asarray(log_prob_b, dtype=np.float32),
            "advantage": advantages,
            "returns": returns,
        }
        indices = np.arange(len(rewards_arr))
        for _ in range(4):
            rng.shuffle(indices)
            for start in range(0, len(indices), 32):
                idx = indices[start : start + 32]
                updater.update(
                    {
                        "obs_a": batch["obs_a"][idx],
                        "obs_b": batch["obs_b"][idx],
                        "action_a": batch["action_a"][idx],
                        "action_b": batch["action_b"][idx],
                        "old_log_prob_a": batch["old_log_prob_a"][idx],
                        "old_log_prob_b": batch["old_log_prob_b"][idx],
                        "advantage": batch["advantage"][idx],
                        "returns": batch["returns"][idx],
                    }
                )

        if (episode + 1) % 10 == 0:
            print(
                f"episode={episode + 1} reward={float(np.mean(rewards_arr)):.3f}",
                flush=True,
            )

    model_dir = Path(__file__).parent / "models"
    model_dir.mkdir(exist_ok=True)
    path = model_dir / "mappo_0.npz"
    save_mappo(actors, critic, path)
    print(f"MAPPO weights saved to {path}", flush=True)


if __name__ == "__main__":
    main()
