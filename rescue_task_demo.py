from __future__ import annotations

import json
import math
import time
from pathlib import Path

from carla_air_env import CarlaAirWorld
from channel import ChannelNetwork
from config import LLMConfig, default_scenario
from coordination import consistency_before_after, execute_role_changes
from decision import (
    OllamaNegotiator,
    build_intent,
    compress_intent,
    consistency_loss,
    should_trigger,
)
from experiment_log import ExperimentLogger
from models import AgentState
from policy import PPOControlPolicy, compute_step_reward
from ppo import PPONetwork, load_ppo_weights
from task_runtime import build_rescue_targets, normalize_ground_position


ROLE_CODE = {
    "search": 1.0,
    "relay": 0.5,
    "confirm": 0.0,
    "return": -1.0,
}


def _policy_observation(
    state: AgentState,
    target: list[float],
    role: str,
    los: bool,
    velocity: list[float],
) -> list[float]:
    dx = target[0] - state.position[0]
    dy = target[1] - state.position[1]
    dz = target[2] - state.position[2]
    return [
        dx,
        dy,
        dz,
        state.battery / 100.0,
        ROLE_CODE[role],
        1.0 if los else 0.0,
        velocity[0] / 4.0,
        velocity[1] / 4.0,
        velocity[2] / 4.0,
    ]


def _link_record(name: str, link) -> dict[str, object]:
    return {
        "name": name,
        "type": link.link_type,
        "los": link.los,
        "delay_ms": round(link.delay_ms, 2),
        "loss_prob": round(link.loss_prob, 4),
    }


def main() -> None:
    scenario = default_scenario()
    world = CarlaAirWorld(
        drone_names=("SimpleFlight", "SimpleFlight2"),
    )
    llm_config = LLMConfig()
    negotiator = OllamaNegotiator(llm_config)
    logger = ExperimentLogger(
        metadata={
            "scenario": "urban_rescue",
            "model": llm_config.model,
            "temperature": llm_config.temperature,
            "seed": 42,
        }
    )
    world.connect()
    ppo_network = PPONetwork(9, 3, 64, seed=0)
    load_ppo_weights(
        ppo_network,
        Path(__file__).parent / "models" / "ppo_0.npz",
    )
    policy = PPOControlPolicy(ppo_network)
    channel = ChannelNetwork(
        scenario,
        seed=7,
        los_provider=world.make_los_provider(),
    )
    world.spawn_test_vehicle()
    world.set_vehicle_autopilot(True)
    ground_start = world.vehicle_state().position
    world.takeoff_all()

    plans = None
    d_before = None
    d_after = None
    hard_before = None
    hard_after = None
    llm_info = None

    try:
        initial_states = world.states()
        search_targets = build_rescue_targets(initial_states)
        for name, target in search_targets.items():
            world.move_drone(name, target, speed=4.0)
        print("Both UAVs started moving to their assigned search areas.", flush=True)

        negotiation_used = False
        prev_distances: dict[str, float] = {}
        prev_positions = {
            "SimpleFlight": initial_states["SimpleFlight"].position,
            "SimpleFlight2": initial_states["SimpleFlight2"].position,
        }
        start_time = time.time()
        for step in range(20):
            if step % 5 == 0:
                world.pulse_ground_vehicle(throttle=0.35, duration_s=0.5)
                world.set_vehicle_autopilot(True)
            raw_states = world.states()
            ground_local = normalize_ground_position(
                raw_states["ugv_1"].position,
                ground_start,
            )
            task_states = {
                name: AgentState(
                    state.agent_id,
                    state.kind,
                    (
                        ground_local
                        if name == "ugv_1"
                        else list(state.position)
                    ),
                    state.battery,
                )
                for name, state in raw_states.items()
            }

            uav_a = task_states["SimpleFlight"]
            uav_b = task_states["SimpleFlight2"]
            ugv = task_states["ugv_1"]
            intent_a = build_intent(
                uav_a,
                tuple(search_targets["SimpleFlight"]),
            )
            intent_b = build_intent(
                uav_b,
                tuple(search_targets["SimpleFlight2"]),
            )
            loss, hard_violation = consistency_loss(intent_a, intent_b)
            carla_states = world.carla_states()

            a2a = channel.link_state(
                carla_states["SimpleFlight"].position,
                carla_states["SimpleFlight2"].position,
                "A2A",
            )
            a2g_a = channel.link_state(
                carla_states["SimpleFlight"].position,
                carla_states["ugv_1"].position,
                "A2G",
            )
            a2g_b = channel.link_state(
                carla_states["SimpleFlight2"].position,
                carla_states["ugv_1"].position,
                "A2G",
            )
            current_targets = (
                {name: plan.target for name, plan in plans.items()}
                if plans is not None
                else search_targets
            )
            policy_records = {}
            for name, state in (
                ("SimpleFlight", uav_a),
                ("SimpleFlight2", uav_b),
            ):
                target = current_targets[name]
                role = (
                    plans[name].role
                    if plans is not None
                    else "search"
                )
                velocity = [
                    (state.position[index] - prev_positions[name][index]) / 0.5
                    for index in range(3)
                ]
                observation = _policy_observation(
                    state,
                    target,
                    role,
                    a2g_a.los if name == "SimpleFlight" else a2g_b.los,
                    velocity,
                )
                action = policy.act(
                    {
                        "agent": state,
                        "target": target,
                        "observation": observation,
                    }
                )
                world.move_drone(name, action.target, action.speed)
                current_distance = math.dist(state.position, target)
                if name in prev_distances:
                    reward = compute_step_reward(
                        prev_distance=prev_distances[name],
                        curr_distance=current_distance,
                        los=(
                            a2g_a.los
                            if name == "SimpleFlight"
                            else a2g_b.los
                        ),
                        battery=state.battery,
                        hard_violation=hard_violation,
                    )
                else:
                    reward = 0.0
                prev_distances[name] = current_distance
                policy_records[name] = {
                    "target": action.target,
                    "speed": action.speed,
                    "reason": action.reason,
                    "reward": reward,
                }
                prev_positions[name] = list(state.position)

            triggered = should_trigger(
                loss,
                0.2 * loss,
                0.05,
                1.0,
                hard_violation,
            )
            negotiation = None
            if triggered and not negotiation_used:
                llm_start = time.time()
                negotiation = negotiator.negotiate(
                    {
                        "scenario": "urban_rescue",
                        "task_requirement": (
                            "请至少安排一架无人机为 relay、另一架为 "
                            "search，以保证空地链路中继与搜索任务并行。"
                        ),
                        "uav_a_intent": intent_a.__dict__,
                        "uav_b_intent": intent_b.__dict__,
                        "ugv_position": ugv.position,
                        "consistency_loss": round(loss, 4),
                        "hard_violation": hard_violation,
                        "links": {
                            "A2A": _link_record("A2A", a2a),
                            "A2G_A": _link_record("A2G(SimpleFlight)", a2g_a),
                            "A2G_B": _link_record("A2G(SimpleFlight2)", a2g_b),
                        },
                    },
                    known_agents={"SimpleFlight", "SimpleFlight2"},
                )
                llm_elapsed = round(time.time() - llm_start, 3)
                llm_info = {
                    "model": llm_config.model,
                    "elapsed_s": llm_elapsed,
                    "role_changes": negotiation["role_changes"],
                }

                plans = execute_role_changes(
                    states=task_states,
                    role_changes=negotiation["role_changes"],
                    search_targets=search_targets,
                    confirm_target=ugv.position,
                    base=[0.0, 0.0, uav_a.position[2]],
                )
                (
                    d_before,
                    d_after,
                    hard_before,
                    hard_after,
                ) = consistency_before_after(
                    states=task_states,
                    plans=plans,
                    search_targets=search_targets,
                    joint_target=(20.0, 10.0, uav_a.position[2]),
                    plan_id="joint_rescue_1",
                )
                for name in ("SimpleFlight", "SimpleFlight2"):
                    plan = plans[name]
                    if plan.role != "return":
                        world.move_drone(name, plan.target, speed=4.0)
                negotiation_used = True

            message = compress_intent(intent_a, {"goal", "commitment", "belief"})
            message.time = time.time()
            message.dst = "SimpleFlight2"
            sent = channel.send(
                message,
                uav_a.position,
                uav_b.position,
                uav_a.kind,
                uav_b.kind,
            )

            step_payload = {
                "step": step,
                "elapsed_s": round(time.time() - start_time, 2),
                "positions": {
                    "SimpleFlight": uav_a.position,
                    "SimpleFlight2": uav_b.position,
                    "ugv_1": ugv.position,
                },
                "roles": (
                    {
                        name: plan.role
                        for name, plan in plans.items()
                    }
                    if plans is not None
                    else {
                        "SimpleFlight": "search",
                        "SimpleFlight2": "search",
                    }
                ),
                "targets": (
                    {name: plan.target for name, plan in plans.items()}
                    if plans is not None
                    else search_targets
                ),
                "consistency_before": (
                    round(d_before, 4)
                    if d_before is not None
                    else round(loss, 4)
                ),
                "consistency_after": (
                    round(d_after, 4) if d_after is not None else None
                ),
                "hard_before": (
                    hard_before
                    if hard_before is not None
                    else hard_violation
                ),
                "hard_after": hard_after,
                "llm": llm_info if negotiation is not None else None,
                "links": [
                    _link_record("A2A", a2a),
                    _link_record("A2G(SimpleFlight)", a2g_a),
                    _link_record("A2G(SimpleFlight2)", a2g_b),
                ],
                "message_sent": sent,
                "message_bytes": message.size_bytes,
                "policy": policy_records,
            }
            logger.record("step", step_payload)
            print(
                json.dumps(step_payload, ensure_ascii=False),
                flush=True,
            )
            time.sleep(0.5)
    finally:
        world.set_vehicle_autopilot(False)
        world.land_all()
        world.destroy_test_vehicle()

    log_path = logger.write(Path(__file__).parent / "logs")
    print(f"Closed-loop log saved to {log_path}", flush=True)


if __name__ == "__main__":
    main()
