from __future__ import annotations

import csv
from pathlib import Path

from carla_air_env import CarlaAirWorld
from carla_comparison import CarlaMethodRunner
from carla_quant_experiment import run_quant
from config import default_scenario
from policy import PPOControlPolicy
from ppo import PPONetwork, load_ppo_weights
from scene_fusion import FusionWeights


SEEDS = [0, 1, 2]
STEPS = 10
DRONES = ("SimpleFlight", "SimpleFlight2", "SimpleFlight3")


class RuleOnlyNegotiator:
    """规则基线：不调用大模型，只返回空建议，迫使系统回退到场景评分选择中继。"""

    def negotiate(self, context, known_agents):
        return {"role_changes": []}


def write_report(report: dict[str, object], results_dir: Path | None = None):
    results_dir = results_dir or (Path(__file__).parent / "results")
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / "carla_conflict_comparison.csv"
    md_path = results_dir / "carla_conflict_comparison.md"
    fields = [
        "name",
        "samples",
        "avg_steps",
        "avg_D",
        "avg_llm_calls",
        "avg_messages",
        "avg_bytes",
        "avg_energy",
        "avg_relay_link_loss",
    ]
    rows = report["methods"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})

    lines = [
        "# CarlaAir 3 无人机 + 1 无人车冲突场景对比",
        "",
        "| 方法 | 样本 | 平均步数 | 平均 D | LLM 调用 | 消息数 | 字节数 | 平均能耗 | 中继链路平均丢包 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        relay = row["avg_relay_link_loss"] if row["avg_relay_link_loss"] is not None else "N/A"
        lines.append(
            f"| {row['name']} | {row['samples']} | {row['avg_steps']} | {row['avg_D']} | "
            f"{row['avg_llm_calls']} | {row['avg_messages']} | {row['avg_bytes']} | "
            f"{row['avg_energy']} | {relay} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def main():
    world = CarlaAirWorld(drone_names=DRONES)
    world.connect()
    world.spawn_test_vehicle()
    world.takeoff_all()

    network = PPONetwork(9, 3, 64, seed=0)
    load_ppo_weights(network, Path(__file__).parent / "models" / "ppo_0.npz")
    policy = PPOControlPolicy(network)
    try:
        weights = FusionWeights(
            w_consistency=0.7,
            w_comm=0.2,
            w_energy=0.1,
            energy_per_meter=0.001,
        )
        runner = CarlaMethodRunner(
            world,
            policy,
            RuleOnlyNegotiator(),
            drone_names=DRONES,
        )
        report = run_quant(
            runner,
            seeds=SEEDS,
            steps=STEPS,
            weights=weights,
            scenario=default_scenario(),
            run_kwargs={"force_relay": True, "no_llm": True},
        )
    finally:
        world.land_all()
        world.destroy_test_vehicle()

    csv_path, md_path = write_ablation_report("rule", report)
    print(f"csv: {csv_path}")
    print(f"md: {md_path}")


def write_ablation_report(mode: str, report: dict[str, object], results_dir: Path | None = None):
    results_dir = results_dir or (Path(__file__).parent / "results")
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / f"carla_conflict_ablation_{mode}.csv"
    md_path = results_dir / f"carla_conflict_ablation_{mode}.md"
    fields = [
        "name", "samples", "avg_steps", "avg_D", "avg_llm_calls",
        "avg_messages", "avg_bytes", "avg_energy", "avg_relay_link_loss",
    ]
    rows = report["methods"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    lines = [
        f"# CarlaAir 3 无人机冲突消融（{mode}）",
        "",
        "| 方法 | 样本 | 平均步数 | 平均 D | LLM 调用 | 消息数 | 字节数 | 平均能耗 | 中继链路平均丢包 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        relay = row["avg_relay_link_loss"] if row["avg_relay_link_loss"] is not None else "N/A"
        lines.append(
            f"| {row['name']} | {row['samples']} | {row['avg_steps']} | {row['avg_D']} | "
            f"{row['avg_llm_calls']} | {row['avg_messages']} | {row['avg_bytes']} | "
            f"{row['avg_energy']} | {relay} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


if __name__ == "__main__":
    main()
