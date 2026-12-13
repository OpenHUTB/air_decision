from __future__ import annotations

from pathlib import Path

import numpy as np

from ppo import PPONetwork, PPOTrainer, compute_gae, save_ppo_weights
from ppo_env import MockDroneEnv


def _run_episode(network, env, max_steps=200):
    obs = env.reset()
    observations = []
    actions = []
    log_probs = []
    rewards = []
    values = []
    dones = []

    for _ in range(max_steps):
        action, log_prob, value = network.sample(obs)
        next_obs, reward, done, _ = env.step(action)
        observations.append(obs)
        actions.append(action)
        log_probs.append(log_prob)
        rewards.append(reward)
        values.append(value)
        dones.append(done)
        obs = next_obs
        if done:
            break

    return {
        "obs": np.asarray(observations, dtype=np.float32),
        "action": np.asarray(actions, dtype=np.float32),
        "old_log_prob": np.asarray(log_probs, dtype=np.float32),
        "reward": np.asarray(rewards, dtype=np.float32),
        "value": np.asarray(values, dtype=np.float32),
        "done": np.asarray(dones, dtype=bool),
    }


def main() -> None:
    network = PPONetwork(
        observation_dim=9,
        action_dim=3,
        hidden_dim=64,
        seed=0,
    )
    trainer = PPOTrainer(network, lr=3e-4, clip=0.2)
    env = MockDroneEnv(seed=0)
    rng = np.random.default_rng(0)

    for episode in range(200):
        trajectory = _run_episode(network, env)
        advantages, returns = compute_gae(
            trajectory["reward"],
            trajectory["value"],
            trajectory["done"],
            gamma=0.99,
            lam=0.95,
        )
        indices = np.arange(len(trajectory["reward"]))
        for _ in range(4):
            rng.shuffle(indices)
            for start in range(0, len(indices), 32):
                batch_indices = indices[start : start + 32]
                trainer.update(
                    {
                        "obs": trajectory["obs"][batch_indices],
                        "action": trajectory["action"][batch_indices],
                        "old_log_prob": trajectory["old_log_prob"][batch_indices],
                        "advantage": advantages[batch_indices],
                        "returns": returns[batch_indices],
                    }
                )

        if (episode + 1) % 10 == 0:
            print(
                f"episode={episode + 1} "
                f"reward={float(np.mean(trajectory['reward'])):.3f} "
                f"steps={len(trajectory['reward'])}",
                flush=True,
            )

    model_dir = Path(__file__).parent / "models"
    model_dir.mkdir(exist_ok=True)
    weight_path = model_dir / "ppo_0.npz"
    save_ppo_weights(network, weight_path)
    print(f"PPO weights saved to {weight_path}", flush=True)


if __name__ == "__main__":
    main()
