from __future__ import annotations

import time

import carla


def main() -> None:
    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)
    print("available maps:", client.get_available_maps()[:5], "...")

    for attempt in range(10):
        try:
            world = client.get_world()
            print("episode ready")
            print("map:", world.get_map().name)
            vehicles = world.get_actors().filter("vehicle.*")
            print("vehicles:", len(vehicles))
            for vehicle in list(vehicles)[:5]:
                print(vehicle.type_id, vehicle.get_transform().location)
            return
        except RuntimeError as exc:
            print(f"waiting {attempt + 1}/10: {exc}")
            time.sleep(2)

    raise SystemExit(
        "Carla 服务端已连接，但世界场景没有加载。"
        "请确认仿真器窗口已经显示城市，而不是启动画面。"
    )


if __name__ == "__main__":
    main()
