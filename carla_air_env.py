from __future__ import annotations

import time

from geometry import ned_to_carla, ray_cast_los
from models import AgentState


class CarlaAirWorld:
    """连接 Carla 与 AirSim，读取无人车和无人机状态。"""

    def __init__(
        self,
        carla_host: str = "localhost",
        carla_port: int = 2000,
        airsim_ip: str = "127.0.0.1",
        airsim_port: int = 41451,
        drone_names: tuple[str, ...] = ("Drone1", "Drone2"),
    ):
        self.carla_host = carla_host
        self.carla_port = carla_port
        self.airsim_ip = airsim_ip
        self.airsim_port = airsim_port
        self.drone_names = drone_names
        self.carla_client = None
        self.world = None
        self.traffic_manager = None
        self.airsim_client = None
        self.drone_clients: dict[str, object] = {}
        self.test_vehicle = None

    def connect(self) -> None:
        try:
            import carla
        except ImportError as exc:
            raise RuntimeError("未安装 carla 包，请在 hutb 的 PythonAPI 环境运行") from exc

        self.carla_client = carla.Client(self.carla_host, self.carla_port)
        self.carla_client.set_timeout(10.0)
        self.world = self.carla_client.get_world()
        self.traffic_manager = self.carla_client.get_trafficmanager()
        self.traffic_manager.set_synchronous_mode(False)

        try:
            import airsim
        except ImportError:
            try:
                import cosysairsim as airsim
            except ImportError as exc:
                raise RuntimeError(
                    "未安装 AirSim Python 客户端。"
                    "请运行：pip install cosysairsim"
                ) from exc

        self.airsim_client = airsim.MultirotorClient(
            ip=self.airsim_ip, port=self.airsim_port
        )
        self.airsim_client.confirmConnection()

        # 当前 CarlaAir 版本可能只自动创建 SimpleFlight。
        # 缺少的无人机通过运行时接口补齐，保证实验环境始终一致。
        existing = set(self.airsim_client.listVehicles())
        for index, name in enumerate(self.drone_names):
            if name in existing:
                continue
            spawn_pose = airsim.Pose(
                airsim.Vector3r(index * 5.0, 0.0, -2.0),
                airsim.Quaternionr(0.0, 0.0, 0.0, 1.0),
            )
            created = self.airsim_client.simAddVehicle(
                name,
                "SimpleFlight",
                spawn_pose,
                "",
            )
            if not created:
                raise RuntimeError(
                    f"无法创建无人机 {name}。"
                    "请确认 CarlaAir 支持 simAddVehicle 接口。"
                )

        for name in self.drone_names:
            self.drone_clients[name] = self.airsim_client

    def get_vehicle(self):
        if self.world is None:
            raise RuntimeError("请先调用 connect()")
        vehicles = self.world.get_actors().filter("vehicle.*")
        if not vehicles:
            raise RuntimeError("场景中没有车辆，请先生成一辆车")
        return vehicles[0]

    def spawn_test_vehicle(self):
        if self.test_vehicle is not None and self.test_vehicle.is_alive:
            return self.test_vehicle

        blueprints = self.world.get_blueprint_library().filter("vehicle.*")
        if not blueprints:
            raise RuntimeError("场景没有可用车辆蓝图")
        preferred = self.world.get_blueprint_library().filter("vehicle.tesla.model3")
        blueprint = preferred[0] if preferred else blueprints[0]
        blueprint.set_attribute("role_name", "hero")
        spawn_points = self.world.get_map().get_spawn_points()

        for _ in range(30):
            vehicles = list(self.world.get_actors().filter("vehicle.*"))
            if vehicles:
                vehicle = vehicles[0]
                current = vehicle.get_transform().location
                waypoint = self.world.get_map().get_waypoint(
                    current,
                    project_to_road=True,
                    lane_type=6,
                )
                if current.distance(waypoint.transform.location) > 2.0:
                    spawn_point = min(
                        spawn_points,
                        key=lambda point: current.distance(point.location),
                    )
                    vehicle.set_autopilot(False)
                    vehicle.set_transform(spawn_point)
                    time.sleep(0.5)
                return vehicle

            for spawn_point in spawn_points:
                actor = self.world.try_spawn_actor(blueprint, spawn_point)
                if actor is not None and actor.is_alive:
                    self.test_vehicle = actor
                    self.test_vehicle.set_autopilot(True)
                    return self.test_vehicle

            time.sleep(1.0)

        raise RuntimeError("等待 CarlaAir 地面车超时")

    def destroy_test_vehicle(self) -> None:
        if self.test_vehicle is not None:
            self.test_vehicle.destroy()
            self.test_vehicle = None

    def vehicle_state(self) -> AgentState:
        vehicle = self.get_vehicle()
        transform = vehicle.get_transform()
        loc = transform.location
        return AgentState(
            "ugv_1",
            "ugv",
            [round(loc.x, 2), round(loc.y, 2), round(loc.z, 2)],
            100.0,
        )

    @staticmethod
    def _ned_to_carla(pos) -> list[float]:
        return ned_to_carla([pos.x_val, pos.y_val, pos.z_val])

    @staticmethod
    def _carla_to_ned(pos: list[float]) -> list[float]:
        return [pos[0] + 172.20, pos[1] - 183.86, 27.45 - pos[2]]

    def drone_state(self, name: str) -> AgentState:
        client = self.drone_clients[name]
        state = client.getMultirotorState(vehicle_name=name)
        p = state.kinematics_estimated.position
        x, y, z = self._ned_to_carla(p)
        return AgentState(name, "uav", [round(x, 2), round(y, 2), round(z, 2)], 100.0)

    def states(self) -> dict[str, AgentState]:
        result = {"ugv_1": self.vehicle_state()}
        for name in self.drone_names:
            result[name] = self.drone_state(name)
        return result

    def drone_carla_state(self, name: str) -> AgentState:
        client = self.drone_clients[name]
        state = client.getMultirotorState(vehicle_name=name)
        p = state.kinematics_estimated.position
        position = ned_to_carla([p.x_val, p.y_val, p.z_val])
        return AgentState(name, "uav", position, 100.0)

    def carla_states(self) -> dict[str, AgentState]:
        result = {"ugv_1": self.vehicle_state()}
        for name in self.drone_names:
            result[name] = self.drone_carla_state(name)
        return result

    def make_los_provider(self):
        import carla

        def provider(src: list[float], dst: list[float]) -> bool:
            return ray_cast_los(
                src,
                dst,
                lambda s, d: self.world.cast_ray(
                    carla.Location(x=s[0], y=s[1], z=s[2]),
                    carla.Location(x=d[0], y=d[1], z=d[2]),
                ),
            )

        return provider

    def takeoff_all(self) -> None:
        for name, client in self.drone_clients.items():
            client.enableApiControl(True, vehicle_name=name)
            client.armDisarm(True, vehicle_name=name)
            client.takeoffAsync(timeout_sec=20, vehicle_name=name).join()

    def land_all(self) -> None:
        for name, client in self.drone_clients.items():
            client.landAsync(timeout_sec=20, vehicle_name=name).join()
            client.armDisarm(False, vehicle_name=name)

    def set_vehicle_autopilot(self, enabled: bool = True) -> None:
        if enabled:
            self.enable_ground_autopilot()
        else:
            self.get_vehicle().set_autopilot(False)

    def enable_ground_autopilot(self) -> None:
        if self.traffic_manager is None:
            raise RuntimeError("traffic manager is not initialized")
        vehicle = self.get_vehicle()
        vehicle.set_autopilot(
            True,
            self.traffic_manager.get_port(),
        )

    def pulse_ground_vehicle(
        self,
        throttle: float = 0.35,
        duration_s: float = 0.8,
    ) -> None:
        import carla

        vehicle = self.get_vehicle()
        try:
            vehicle.set_autopilot(False)
            vehicle.apply_control(
                carla.VehicleControl(
                    throttle=throttle,
                    steer=0.0,
                    brake=0.0,
                )
            )
            time.sleep(duration_s)
        finally:
            vehicle.apply_control(carla.VehicleControl(brake=1.0))

    def move_vehicle_toward(
        self,
        target: list[float],
        speed: float = 3.0,
    ) -> None:
        import math

        import carla

        vehicle = self.get_vehicle()
        transform = vehicle.get_transform()
        loc = transform.location
        dx = target[0] - loc.x
        dy = target[1] - loc.y
        distance = math.sqrt(dx * dx + dy * dy)
        if distance < 2.0:
            vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
            return
        desired_yaw = math.degrees(math.atan2(dy, dx))
        current_yaw = transform.rotation.yaw
        error = (desired_yaw - current_yaw + 180.0) % 360.0 - 180.0
        steer = max(-1.0, min(1.0, error / 60.0))
        vehicle.apply_control(
            carla.VehicleControl(throttle=0.5, steer=steer, brake=0.0)
        )

    def ground_moved(
        self,
        reference: list[float],
        threshold: float = 1.0,
    ) -> bool:
        current = self.vehicle_state().position
        distance = sum(
            (current[index] - reference[index]) ** 2
            for index in range(3)
        ) ** 0.5
        return distance >= threshold

    def move_drone(self, name: str, target: list[float], speed: float = 5.0) -> None:
        x, y, z = self._carla_to_ned(target)
        self.drone_clients[name].moveToPositionAsync(x, y, z, speed, vehicle_name=name)

    def wait_for_arrival(
        self,
        name: str,
        target: list[float],
        tol: float = 2.0,
        timeout: float = 30.0,
    ) -> bool:
        import math

        deadline = time.time() + timeout
        while time.time() < deadline:
            state = self.drone_carla_state(name)
            distance = math.dist(state.position, target)
            if distance <= tol:
                return True
            time.sleep(0.5)
        return False

    def return_to_start(
        self,
        drone_positions: dict[str, list[float]],
        tol: float = 2.0,
        timeout: float = 30.0,
    ) -> None:
        for name, position in drone_positions.items():
            self.move_drone(name, position, 4.0)
        for name, position in drone_positions.items():
            self.wait_for_arrival(name, position, tol=tol, timeout=timeout)

    def teleport_drone(self, name: str, position: list[float]) -> None:
        try:
            import airsim
        except ImportError:
            import cosysairsim as airsim

        x, y, z = self._carla_to_ned(position)
        pose = airsim.Pose(
            airsim.Vector3r(x, y, z),
            airsim.Quaternionr(0.0, 0.0, 0.0, 1.0),
        )
        self.drone_clients[name].simSetVehiclePose(pose, True, vehicle_name=name)

    def teleport_vehicle(self, position: list[float], yaw: float = 0.0) -> None:
        import carla

        vehicle = self.get_vehicle()
        transform = vehicle.get_transform()
        transform.location = carla.Location(
            x=position[0],
            y=position[1],
            z=position[2],
        )
        transform.rotation.yaw = yaw
        vehicle.set_transform(transform)
