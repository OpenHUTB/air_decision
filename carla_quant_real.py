from __future__ import annotations

import csv
import sys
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


ALL_DRONES = (
    "SimpleFlight",
    "SimpleFlight2",
    "SimpleFlight3",
    "SimpleFlight4",
    "SimpleFlight5",
)
ROAD_Y = 69.7
BASE_ALT = 100.0
ALT_STEP = 8.0
INITIAL_X = [-8.0, 2.0, 12.0, 22.0, 32.0]
TARGET_X = [24.0, 40.0, 56.0, 72.0, 88.0]
Y_OFFSETS = [-8.0, -4.0, 0.0, 4.0, 8.0]
STEPS = 10
SEEDS = [0, 1, 2]


def build_slices(uav_count: int):
    return ALL_DRONES[:uav_count], INITIAL_X[:uav_count], TARGET_X[:uav_count], Y_OFFSETS[:uav_count]


def write_report(report: dict[str, object], uav_count: int, results_dir: Path | None = None):
    results_dir = results_dir or (Path(__file__).parent / "results")
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / f"carla_quant_real_comparison_{uav_count}.csv"
    md_path = results_dir / f"carla_quant_real_comparison_{uav_count}.md"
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
        "# CarlaAir 真实定量对比",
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


def deploy_drones(world: CarlaAirWorld, initial_positions: dict[str, list[float]]) -> None:
    # 先原地爬升到各自安全高度，等待稳定，再水平飞到起始位置。
    for name, position in initial_positions.items():
        state = world.drone_carla_state(name)
        climb = [state.position[0], state.position[1], position[2]]
        world.move_drone(name, climb, 4.0)
        world.wait_for_arrival(name, climb, tol=2.0, timeout=60.0)
    for name, position in initial_positions.items():
        world.move_drone(name, position, 4.0)
        world.wait_for_arrival(name, position, tol=2.0, timeout=60.0)


def main():
    uav_count = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    drones, initial_x, target_x, y_offsets = build_slices(uav_count)
    initial_positions = {
        name: [initial_x[index], ROAD_Y + y_offsets[index], BASE_ALT + ALT_STEP * index]
        for index, name in enumerate(drones)
    }

    world = CarlaAirWorld(drone_names=drones)
    world.connect()
    world.spawn_test_vehicle()
    world.takeoff_all()
    world.set_vehicle_autopilot(False)

    # 完全用正常飞行完成初始布置，不瞬移。
    deploy_drones(world, initial_positions)
    world.teleport_vehicle([-12.0, ROAD_Y, 0.6], yaw=0.0)

    network = PPONetwork(9, 3, 64, seed=0)
    load_ppo_weights(network, Path(__file__).parent / "models" / "ppo_0.npz")
    policy = PPOControlPolicy(network)
    runner = CarlaMethodRunner(
        world,
        policy,
        OllamaNegotiator(LLMConfig(), allowed_roles={"search", "relay"}),
        drone_names=drones,
        confirm_target=[target_x[-1], ROAD_Y, 0.6],
    )
    scenario = default_scenario()
    scenario.targets = [
        [target_x[index], ROAD_Y + y_offsets[index], BASE_ALT + ALT_STEP * index]
        for index in range(len(drones))
    ]
    weights = FusionWeights(
        w_consistency=0.7,
        w_comm=0.2,
        w_energy=0.1,
        energy_per_meter=0.001,
    )

    rows = []
    try:
        for method in METHODS:
            records = []
            for seed_index, seed in enumerate(SEEDS):
                if seed_index > 0:
                    print(f"returning to start for seed {seed} ...", flush=True)
                    world.return_to_start(initial_positions)
                print(f"running {method} seed {seed} ...", flush=True)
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

    csv_path, md_path = write_report(report, uav_count)
    print(f"csv: {csv_path}")
    print(f"md: {md_path}")


if __name__ == "__main__":
    main()
