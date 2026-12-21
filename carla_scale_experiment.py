from __future__ import annotations

import csv
import time
from pathlib import Path

from carla_air_env import CarlaAirWorld
from carla_comparison import CarlaMethodRunner
from carla_quant_experiment import METHODS, summarize
from config import LLMConfig, default_scenario
from decision import OllamaNegotiator
from policy import PPOControlPolicy
from ppo import PPONetwork, load_ppo_weights
from scene_fusion import FusionWeights


SEEDS = [0, 1, 2]
STEPS = 10
DRONES = (
    "SimpleFlight",
    "SimpleFlight2",
    "SimpleFlight3",
    "SimpleFlight4",
    "SimpleFlight5",
)

ROAD_Y = 69.7
DRONE_ALT = 100.0
INITIAL_X = [-8.0, 2.0, 12.0, 22.0, 32.0]
TARGET_X = [24.0, 40.0, 56.0, 72.0, 88.0]
Y_OFFSETS = [-8.0, -4.0, 0.0, 4.0, 8.0]


def write_report(report: dict[str, object], results_dir: Path | None = None):
    results_dir = results_dir or (Path(__file__).parent / "results")
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / "carla_scale_comparison.csv"
    md_path = results_dir / "carla_scale_comparison.md"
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
        "# CarlaAir 5 无人机 + 1 无人车对比",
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
    print("connecting ...", flush=True)
    world.connect()
    print("connected", flush=True)
    print("spawning ground vehicle ...", flush=True)
    world.spawn_test_vehicle()
    print("ground vehicle spawned", flush=True)
    print("taking off ...", flush=True)
    world.takeoff_all()
    print("takeoff done", flush=True)
    world.set_vehicle_autopilot(False)
    for index, name in enumerate(DRONES):
        world.teleport_drone(
            name,
            [INITIAL_X[index], ROAD_Y + Y_OFFSETS[index], DRONE_ALT],
        )
    world.teleport_vehicle([-12.0, ROAD_Y, 0.6], yaw=0.0)
    print("agents placed on safe road", flush=True)

    network = PPONetwork(9, 3, 64, seed=0)
    load_ppo_weights(network, Path(__file__).parent / "models" / "ppo_0.npz")
    policy = PPOControlPolicy(network)
    runner = CarlaMethodRunner(
        world,
        policy,
        OllamaNegotiator(LLMConfig()),
        drone_names=DRONES,
        confirm_target=[TARGET_X[-1], ROAD_Y, 0.6],
    )
    scenario = default_scenario()
    scenario.targets = [
        [TARGET_X[index], ROAD_Y + Y_OFFSETS[index], DRONE_ALT]
        for index in range(len(DRONES))
    ]

    try:
        weights = FusionWeights(
            w_consistency=0.7,
            w_comm=0.2,
            w_energy=0.1,
            energy_per_meter=0.001,
        )
        rows = []
        for method in METHODS:
            records = []
            for seed in SEEDS:
                for index, name in enumerate(DRONES):
                    world.teleport_drone(
                        name,
                        [INITIAL_X[index], ROAD_Y + Y_OFFSETS[index], DRONE_ALT],
                    )
                world.teleport_vehicle([-12.0, ROAD_Y, 0.6], yaw=0.0)
                time.sleep(1.5)
                record = runner.run(
                    method,
                    steps=STEPS,
                    weights=weights,
                    scenario=scenario,
                    force_relay=True,
                )
                records.append(record)
            rows.append({"name": method, **summarize(records)})
        report = {"methods": rows}
    finally:
        world.destroy_test_vehicle()

    csv_path, md_path = write_report(report)
    print(f"csv: {csv_path}")
    print(f"md: {md_path}")


if __name__ == "__main__":
    main()
