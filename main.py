from __future__ import annotations

from config import LLMConfig, default_scenario
from channel import ChannelNetwork
from controller import RuleController
from decision import LLMNegotiator, build_intent, compress_intent, consistency_loss, should_trigger
from env import MockWorld


def main() -> None:
    scenario = default_scenario()
    world = MockWorld(scenario)
    channel = ChannelNetwork(scenario, seed=0)
    negotiator = LLMNegotiator(LLMConfig())
    controller = RuleController(base=(0.0, 0.0, 0.0))

    dt = scenario.dt
    decision_interval = int(scenario.decision_dt / dt)
    for step in range(scenario.max_steps):
        now = step * dt
        states = world.states()

        if step % decision_interval == 0:
            uav_a = states["uav_a"]
            uav_b = states["uav_b"]
            intent_a = build_intent(uav_a, scenario.targets[0])
            intent_b = build_intent(uav_b, scenario.targets[1])
            d, hard = consistency_loss(intent_a, intent_b)

            if should_trigger(d, 0.2 * d, 0.05, 1.0, hard):
                result = negotiator.negotiate({"conflict": d, "hard_violation": hard})
                print(f"t={now:.1f}s 触发协商 D={d:.2f} 建议={result}")
            else:
                print(f"t={now:.1f}s 无需协商 D={d:.2f}")

            msg = compress_intent(intent_a, {"goal", "commitment"})
            channel.send(msg, uav_a.position, uav_b.position, uav_a.kind, uav_b.kind)

        for agent_id, state in states.items():
            target = list(scenario.targets[0])
            speed = 15.0 if state.kind == "uav" else 5.0
            pos = controller.action(state, target, speed, dt)
            world.apply_action(agent_id, pos)

    print("mock 流程跑通")


if __name__ == "__main__":
    main()
