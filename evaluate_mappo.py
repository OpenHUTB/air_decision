from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from mappo import MAPPOActors, MAPPOCritic, load_mappo
from mock_multi_env import MockMultiEnv
from models import AgentState
from policy import PPOControlPolicy
from ppo import PPONetwork, load_ppo_weights


TARGETS = {
    "SimpleFlight": [10.0, 0.0, 0.0],
    "SimpleFlight2": [0.0, 10.0, 0.0],
}
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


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


def evaluate_ppo(seed, episodes):
    network = PPONetwork(9, 3, 64, seed=0)
    load_ppo_weights(
        network,
        Path(__file__).parent / "models" / "ppo_0.npz",
    )
    policy = PPOControlPolicy(network)
    successes = []
    rewards = []
    for _ in range(episodes):
        env = MockMultiEnv(seed=0)
        states = env.reset(seed)
        episode_reward = 0.0
        success = False
        for _ in range(200):
            actions = {}
            for name in TARGETS:
                agent = AgentState(name, "uav", states[name], 100.0)
                output = policy.act(
                    {
                        "agent": agent,
                        "target": TARGETS[name],
                        "observation": _observation(states[name], TARGETS[name]),
                    }
                )
                actions[name] = [
                    output.target[i] - states[name][i] for i in range(3)
                ]
            states, step_rewards, done, info = env.step(actions)
            episode_reward += sum(step_rewards.values())
            success = info.get("success", False)
            if done:
                break
        successes.append(success)
        rewards.append(episode_reward)
    return {
        "success_rate": sum(successes) / len(successes),
        "avg_reward": sum(rewards) / len(rewards),
    }


def evaluate_mappo(seed, episodes):
    actors = MAPPOActors(9, 3, 64, seed=0)
    critic = MAPPOCritic(18, 64, seed=0)
    load_mappo(
        actors,
        critic,
        Path(__file__).parent / "models" / "mappo_0.npz",
    )
    successes = []
    rewards = []
    for _ in range(episodes):
        env = MockMultiEnv(seed=0)
        states = env.reset(seed)
        episode_reward = 0.0
        success = False
        for _ in range(200):
            obs_a = _observation(states["SimpleFlight"], TARGETS["SimpleFlight"])
            obs_b = _observation(states["SimpleFlight2"], TARGETS["SimpleFlight2"])
            action_a, action_b, _, _, _ = actors.sample(obs_a, obs_b)
            states, step_rewards, done, info = env.step(
                {"SimpleFlight": action_a, "SimpleFlight2": action_b}
            )
            episode_reward += sum(step_rewards.values())
            success = info.get("success", False)
            if done:
                break
        successes.append(success)
        rewards.append(episode_reward)
    return {
        "success_rate": sum(successes) / len(successes),
        "avg_reward": sum(rewards) / len(rewards),
    }


def build_comparison(seeds=None, episodes=5):
    seeds = seeds or SEEDS
    ppo_summary = {
        "success_rate": 0.0,
        "avg_reward": 0.0,
    }
    mappo_summary = {
        "success_rate": 0.0,
        "avg_reward": 0.0,
    }
    for seed in seeds:
        ppo = evaluate_ppo(seed, episodes)
        mappo = evaluate_mappo(seed, episodes)
        ppo_summary["success_rate"] += ppo["success_rate"]
        ppo_summary["avg_reward"] += ppo["avg_reward"]
        mappo_summary["success_rate"] += mappo["success_rate"]
        mappo_summary["avg_reward"] += mappo["avg_reward"]
    count = len(seeds)
    return {
        "methods": [
            {
                "name": "PPO",
                "summary": {
                    "success_rate": ppo_summary["success_rate"] / count,
                    "avg_reward": ppo_summary["avg_reward"] / count,
                },
            },
            {
                "name": "MAPPO",
                "summary": {
                    "success_rate": mappo_summary["success_rate"] / count,
                    "avg_reward": mappo_summary["avg_reward"] / count,
                },
            },
        ]
    }


def main():
    report = build_comparison()
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    path = log_dir / f"mappo_ppo_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
