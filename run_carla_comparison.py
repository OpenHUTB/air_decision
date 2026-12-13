from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from carla_air_env import CarlaAirWorld
from carla_comparison import CarlaMethodRunner
from config import LLMConfig
from decision import OllamaNegotiator
from policy import PPOControlPolicy
from ppo import PPONetwork, load_ppo_weights


METHODS = ["proposed", "periodic_full", "fixed_threshold", "central_llm"]


def build_report(runner, steps=10):
    report = {"methods": []}
    for method in METHODS:
        report["methods"].append(
            {"name": method, "summary": runner.run(method, steps=steps)}
        )
    return report


def main():
    world = CarlaAirWorld(
        drone_names=("SimpleFlight", "SimpleFlight2"),
    )
    world.connect()
    world.spawn_test_vehicle()
    world.takeoff_all()

    network = PPONetwork(9, 3, 64, seed=0)
    load_ppo_weights(network, Path(__file__).parent / "models" / "ppo_0.npz")
    policy = PPOControlPolicy(network)
    runner = CarlaMethodRunner(
        world,
        policy,
        OllamaNegotiator(LLMConfig()),
    )

    try:
        report = build_report(runner, steps=10)
    finally:
        world.land_all()
        world.destroy_test_vehicle()

    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    path = log_dir / f"carla_four_methods_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
