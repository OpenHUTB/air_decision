from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from experiment_runner import ExperimentRunner
from metrics import summarize
from methods import MockNegotiator
from mock_multi_env import MockMultiEnv
from policy import PPOControlPolicy
from ppo import PPONetwork, load_ppo_weights


METHODS = ["proposed", "periodic_full", "fixed_threshold", "central_llm"]
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def build_report(policy, seeds=None, episodes=5):
    seeds = seeds or SEEDS
    report = {"methods": []}
    for method in METHODS:
        runner = ExperimentRunner(
            MockMultiEnv(seed=0),
            policy,
            MockNegotiator(),
        )
        records = []
        for seed in seeds:
            records.extend(runner.run(method, seed, episodes))
        report["methods"].append(
            {"name": method, "summary": summarize(records)}
        )
    return report


def main():
    network = PPONetwork(9, 3, 64, seed=0)
    load_ppo_weights(network, Path(__file__).parent / "models" / "ppo_0.npz")
    report = build_report(PPOControlPolicy(network))

    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    path = log_dir / f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(path)


if __name__ == "__main__":
    main()
