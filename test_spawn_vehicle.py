from __future__ import annotations

import time

import carla


def main() -> None:
    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)
    world = client.get_world()
    blueprint_library = world.get_blueprint_library()
    vehicle_bps = blueprint_library.filter("vehicle.*")
    if not vehicle_bps:
        raise RuntimeError("没有可用车辆蓝图")

    preferred = blueprint_library.filter("vehicle.tesla.model3")
    blueprint = preferred[0] if preferred else vehicle_bps[0]
    blueprint.set_attribute("role_name", "hero")

    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError("地图没有生成点")

    vehicle = world.try_spawn_actor(blueprint, spawn_points[0])
    if vehicle is None:
        raise RuntimeError("车辆生成失败，生成点可能被占用")

    try:
        vehicle.set_autopilot(True)
        print("spawned", vehicle.type_id, vehicle.id)
        for _ in range(5):
            transform = vehicle.get_transform()
            velocity = vehicle.get_velocity()
            loc = transform.location
            print(
                f"position=({loc.x:.2f},{loc.y:.2f},{loc.z:.2f}) "
                f"velocity=({velocity.x:.2f},{velocity.y:.2f},{velocity.z:.2f})"
            )
            time.sleep(1)
    finally:
        vehicle.destroy()
        print("vehicle destroyed")


if __name__ == "__main__":
    main()
