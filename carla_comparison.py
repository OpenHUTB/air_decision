from __future__ import annotations


def should_call_llm(method, negotiated, loss, hard_violation):
    if hard_violation:
        return True
    if method == "central_llm":
        return True
    if method == "proposed":
        return not negotiated and loss > 0.5
    return False


def message_enabled(method, loss, negotiated):
    if method == "periodic_full":
        return True
    if method == "fixed_threshold":
        return loss > 0.5
    if method == "proposed":
        return not negotiated
    return True


def build_record(method, step, positions, D, messages, bytes_sent, llm_calls):
    return {
        "method": method,
        "step": step,
        "positions": positions,
        "D": D,
        "messages": messages,
        "bytes": bytes_sent,
        "llm_calls": llm_calls,
    }


class CarlaMethodRunner:
    def __init__(self, world, ppo_policy, llm_negotiator):
        self.world = world
        self.ppo_policy = ppo_policy
        self.llm_negotiator = llm_negotiator

    def run(self, method, steps=10):
        negotiated = False
        roles = {"SimpleFlight": "search", "SimpleFlight2": "search"}
        totals = {"messages": 0, "bytes": 0, "llm_calls": 0, "D": 0.0}

        for step in range(steps):
            states = self.world.carla_states()
            targets = {
                "SimpleFlight": [
                    states["SimpleFlight"].position[0] + 10.0,
                    states["SimpleFlight"].position[1],
                    states["SimpleFlight"].position[2],
                ],
                "SimpleFlight2": [
                    states["SimpleFlight2"].position[0],
                    states["SimpleFlight2"].position[1] + 10.0,
                    states["SimpleFlight2"].position[2],
                ],
            }
            loss = 0.0 if roles["SimpleFlight2"] == "relay" else 0.7

            will_llm = should_call_llm(method, negotiated, loss, False)
            send_message = message_enabled(method, loss, negotiated)

            if will_llm:
                result = self.llm_negotiator.negotiate(
                    {"method": method, "loss": loss},
                    known_agents={"SimpleFlight", "SimpleFlight2"},
                )
                for change in result.get("role_changes", []):
                    roles[change["agent"]] = change["new_role"]
                if method == "proposed":
                    negotiated = True
                totals["llm_calls"] += 1

            if send_message:
                totals["messages"] += 1
                totals["bytes"] += 165

            for name in ("SimpleFlight", "SimpleFlight2"):
                observation = [
                    targets[name][0] - states[name].position[0],
                    targets[name][1] - states[name].position[1],
                    targets[name][2] - states[name].position[2],
                    1.0,
                    1.0 if roles[name] == "search" else 0.5,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ]
                output = self.ppo_policy.act(
                    {
                        "agent": states[name],
                        "target": targets[name],
                        "observation": observation,
                    }
                )
                self.world.move_drone(name, output.target, output.speed)
            totals["D"] += loss

        return {
            "llm_calls": totals["llm_calls"],
            "messages": totals["messages"],
            "bytes": totals["bytes"],
            "avg_D": totals["D"] / max(steps, 1),
            "steps": steps,
        }
