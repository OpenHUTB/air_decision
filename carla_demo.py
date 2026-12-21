from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

from carla_air_env import CarlaAirWorld
from carla_comparison import CarlaMethodRunner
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


def main():
    uav_count = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    DRONES = ALL_DRONES[:uav_count]
    initial_x = INITIAL_X[:uav_count]
    target_x = TARGET_X[:uav_count]
    y_offsets = Y_OFFSETS[:uav_count]

    world = CarlaAirWorld(drone_names=DRONES)
    world.connect()
    world.spawn_test_vehicle()
    world.takeoff_all()
    world.set_vehicle_autopilot(False)

    # 一次性初始布置，之后不再瞬移。
    for index, name in enumerate(DRONES):
        world.teleport_drone(
            name,
            [initial_x[index], ROAD_Y + y_offsets[index], BASE_ALT + ALT_STEP * index],
        )
    world.teleport_vehicle([-12.0, ROAD_Y, 0.6], yaw=0.0)

    network = PPONetwork(9, 3, 64, seed=0)
    load_ppo_weights(network, Path(__file__).parent / "models" / "ppo_0.npz")
    policy = PPOControlPolicy(network)
    runner = CarlaMethodRunner(
        world,
        policy,
        OllamaNegotiator(LLMConfig(), allowed_roles={"search", "relay"}),
        drone_names=DRONES,
        confirm_target=[target_x[-1], ROAD_Y, 0.6],
    )
    scenario = default_scenario()
    scenario.targets = [
        [target_x[index], ROAD_Y + y_offsets[index], BASE_ALT + ALT_STEP * index]
        for index in range(len(DRONES))
    ]

    record = runner.run(
        "proposed",
        steps=40,
        weights=FusionWeights(
            w_consistency=0.7,
            w_comm=0.2,
            w_energy=0.1,
            energy_per_meter=0.001,
        ),
        scenario=scenario,
        force_relay=True,
        step_delay=0.5,
    )
    world.destroy_test_vehicle()

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"carla_demo_{stamp}.json"
    out_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(out_path)
    print(record)
    negotiation = record.get("negotiation")
    if negotiation:
        print("\n协商过程：")
        print(f"  触发前一致性损失 D = {negotiation['before_D']}")
        print(f"  大模型/规则给出角色变化：{negotiation['llm_changes']}")
        print(f"  是否使用大模型：{negotiation['llm_used']}")
        print(f"  选中中继：{negotiation['relay_agent']}")
        print(f"  中继链路丢包：{negotiation['relay_link_loss']}")
        print(f"  触发后一致性损失 D = {negotiation['after_D']}")


if __name__ == "__main__":
    main()
