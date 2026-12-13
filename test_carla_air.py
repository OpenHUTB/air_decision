from __future__ import annotations

import time

from carla_air_env import CarlaAirWorld


def main() -> None:
    world = CarlaAirWorld(
        drone_names=("SimpleFlight", "SimpleFlight2"),
    )
    world.connect()
    print("已连接 Carla 与 AirSim")

    world.spawn_test_vehicle()
    print("车辆状态：", world.vehicle_state())

    world.takeoff_all()
    print("无人机已起飞")

    try:
        for _ in range(5):
            states = world.states()
            for key, value in states.items():
                print(f"{key}: {value.position}")
            time.sleep(1)
    finally:
        world.land_all()
        world.destroy_test_vehicle()
        print("无人机已降落")


if __name__ == "__main__":
    main()
