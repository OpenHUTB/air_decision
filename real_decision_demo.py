from __future__ import annotations

import time

from carla_air_env import CarlaAirWorld
from channel import ChannelNetwork
from config import LLMConfig, default_scenario
from decision import (
    LLMNegotiator,
    build_intent,
    compress_intent,
    consistency_loss,
    should_trigger,
)


def main() -> None:
    scenario = default_scenario()
    world = CarlaAirWorld(drone_names=("SimpleFlight",))
    channel = ChannelNetwork(scenario, seed=0)
    negotiator = LLMNegotiator(LLMConfig())

    world.connect()
    world.spawn_test_vehicle()
    world.takeoff_all()
    try:
        for step in range(3):
            states = world.states()
            ugv = states["ugv_1"]
            uav = states["SimpleFlight"]
            intent_ugv = build_intent(ugv, scenario.targets[0])
            intent_uav = build_intent(uav, scenario.targets[1])
            loss, hard = consistency_loss(intent_ugv, intent_uav)

            print(
                f"step={step} "
                f"ugv={ugv.position} uav={uav.position} "
                f"D={loss:.2f} hard={hard}"
            )

            if should_trigger(loss, 0.2 * loss, 0.05, 1.0, hard):
                result = negotiator.negotiate(
                    {
                        "ugv_intent": intent_ugv.__dict__,
                        "uav_intent": intent_uav.__dict__,
                        "consistency_loss": loss,
                        "hard_violation": hard,
                    }
                )
                print("negotiation:", result)

            message = compress_intent(intent_uav, {"goal", "commitment"})
            message.time = time.time()
            sent = channel.send(
                message,
                uav.position,
                ugv.position,
                uav.kind,
                ugv.kind,
            )
            print("message sent:", sent, message.payload)
            time.sleep(scenario.decision_dt)
    finally:
        world.land_all()
        world.destroy_test_vehicle()
        print("real decision demo finished")


if __name__ == "__main__":
    main()
