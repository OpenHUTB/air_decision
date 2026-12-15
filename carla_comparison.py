from __future__ import annotations

import math

from channel import ChannelNetwork
from config import default_scenario
from scene_fusion import (
    FusionWeights,
    build_scene_context,
    check_hard_constraints,
    score_decision,
)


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

    def _targets(self, states: dict) -> dict[str, list[float]]:
        return {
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

    def _role_target(
        self,
        name: str,
        role: str,
        states: dict,
        targets: dict[str, list[float]],
    ) -> list[float]:
        if role == "search":
            return targets[name]
        if role == "relay":
            other = "SimpleFlight2" if name == "SimpleFlight" else "SimpleFlight"
            a = states[other].position
            b = states["ugv_1"].position
            return [round((a[i] + b[i]) / 2.0, 2) for i in range(3)]
        if role == "confirm":
            return list(states["ugv_1"].position)
        return [0.0, 0.0, -20.0]

    def _links(
        self,
        states: dict,
        scenario,
        seed: int,
    ) -> dict:
        provider = None
        if hasattr(self.world, "make_los_provider"):
            provider = self.world.make_los_provider()
        channel = ChannelNetwork(scenario, seed=seed, los_provider=provider)
        pairs = [
            (("SimpleFlight", "SimpleFlight2"), "A2A"),
            (("SimpleFlight", "ugv_1"), "A2G"),
            (("SimpleFlight2", "ugv_1"), "A2G"),
        ]
        links = {}
        for (left, right), link_type in pairs:
            if left in states and right in states:
                links[(left, right)] = channel.link_state(
                    states[left].position,
                    states[right].position,
                    link_type,
                )
        return links

    def _energy_for_roles(
        self,
        states: dict,
        roles: dict[str, str],
        targets: dict[str, list[float]],
        weights: FusionWeights,
    ) -> float:
        total = 0.0
        for name in ("SimpleFlight", "SimpleFlight2"):
            target = self._role_target(name, roles[name], states, targets)
            total += math.dist(states[name].position, target) * weights.energy_per_meter
        return total

    def _link_cost(self, links: dict, relay_name: str) -> float:
        link = links.get((relay_name, "ugv_1"))
        if link is None:
            return 0.0
        return 0.15 * link.loss_prob + 0.05 * link.delay_ms / 50.0

    def _validate_plan(
        self,
        changes: list[dict[str, str]],
        states: dict,
        roles: dict[str, str],
        links: dict,
        weights: FusionWeights,
        targets: dict[str, list[float]],
        require_positive_score: bool = True,
    ) -> dict[str, str] | None:
        candidate = dict(roles)
        for change in changes:
            agent = change.get("agent")
            new_role = change.get("new_role")
            if agent not in states:
                return None
            if new_role not in {"search", "relay", "confirm", "return"}:
                return None
            candidate[agent] = new_role
        if check_hard_constraints(states, candidate, weights):
            return None
        changed = candidate != roles
        delta_d = 0.7 if changed else 0.0
        bytes_sent = 165.0 if changed else 0.0
        energy = self._energy_for_roles(states, candidate, targets, weights)
        relay_name = next(
            (name for name, role in candidate.items() if role == "relay"),
            None,
        )
        link_cost = self._link_cost(links, relay_name) if relay_name else 0.0
        if (
            require_positive_score
            and score_decision(
                delta_d,
                bytes_sent,
                energy,
                weights,
                link_cost,
            )
            <= 0.0
        ):
            return None
        return candidate

    def _fallback_plan(
        self,
        states: dict,
        roles: dict[str, str],
        links: dict,
        weights: FusionWeights,
        targets: dict[str, list[float]],
    ) -> dict[str, str] | None:
        best = None
        best_score = 0.0
        for name in ("SimpleFlight", "SimpleFlight2"):
            for new_role in ("relay", "confirm"):
                candidate = dict(roles)
                candidate[name] = new_role
                if check_hard_constraints(states, candidate, weights):
                    continue
                energy = self._energy_for_roles(
                    states,
                    candidate,
                    targets,
                    weights,
                )
                link_cost = self._link_cost(links, name)
                score = score_decision(
                    0.7,
                    165.0,
                    energy,
                    weights,
                    link_cost,
                )
                if score > best_score:
                    best_score = score
                    best = candidate
        return best

    def run(
        self,
        method: str,
        steps: int = 10,
        weights: FusionWeights | None = None,
        scenario=None,
    ) -> dict[str, object]:
        weights = weights or FusionWeights(
            w_consistency=0.6,
            w_comm=0.25,
            w_energy=0.15,
            energy_per_meter=0.005,
        )
        scenario = scenario or default_scenario()
        negotiated = False
        roles = {
            "SimpleFlight": "search",
            "SimpleFlight2": "search",
            "ugv_1": "confirm",
        }
        totals = {
            "messages": 0,
            "bytes": 0,
            "llm_calls": 0,
            "D": 0.0,
            "energy": 0.0,
        }
        relay_link_loss: float | None = None

        for step in range(steps):
            states = self.world.carla_states()
            targets = self._targets(states)
            links = self._links(states, scenario, step)
            loss = 0.0 if negotiated else 0.7

            if method == "proposed":
                if not negotiated:
                    try:
                        context = build_scene_context(
                            states,
                            roles,
                            targets,
                            links,
                        )
                        result = self.llm_negotiator.negotiate(
                            context,
                            known_agents={"SimpleFlight", "SimpleFlight2"},
                        )
                        changes = result.get("role_changes", [])
                    except Exception:
                        changes = []
                    plan = self._validate_plan(
                        changes,
                        states,
                        roles,
                        links,
                        weights,
                        targets,
                    )
                    if plan is None:
                        plan = self._fallback_plan(
                            states,
                            roles,
                            links,
                            weights,
                            targets,
                        )
                    if plan is not None:
                        roles = plan
                        negotiated = True
                        relay_name = next(
                            (
                                name
                                for name, role in roles.items()
                                if role == "relay"
                            ),
                            None,
                        )
                        if relay_name is not None:
                            link = links.get((relay_name, "ugv_1"))
                            relay_link_loss = (
                                link.loss_prob if link is not None else None
                            )
                        totals["llm_calls"] += 1
                        totals["messages"] += 1
                        totals["bytes"] += 165
            elif method == "central_llm":
                try:
                    context = build_scene_context(
                        states,
                        roles,
                        targets,
                        links,
                    )
                    result = self.llm_negotiator.negotiate(
                        context,
                        known_agents={"SimpleFlight", "SimpleFlight2"},
                    )
                    for change in result.get("role_changes", []):
                        if change.get("agent") in roles:
                            roles[change["agent"]] = change["new_role"]
                    negotiated = True
                except Exception:
                    pass
                totals["llm_calls"] += 1
                totals["messages"] += 2
                totals["bytes"] += 330
                relay_name = next(
                    (
                        name
                        for name, role in roles.items()
                        if role == "relay"
                    ),
                    None,
                )
                if relay_name is not None:
                    link = links.get((relay_name, "ugv_1"))
                    relay_link_loss = (
                        link.loss_prob if link is not None else None
                    )
            elif method == "periodic_full":
                totals["messages"] += 2
                totals["bytes"] += 330
            elif method == "fixed_threshold":
                if not negotiated and loss > 0.5:
                    try:
                        context = build_scene_context(
                            states,
                            roles,
                            targets,
                            links,
                        )
                        result = self.llm_negotiator.negotiate(
                            context,
                            known_agents={"SimpleFlight", "SimpleFlight2"},
                        )
                        plan = self._validate_plan(
                            result.get("role_changes", []),
                            states,
                            roles,
                            links,
                            weights,
                            targets,
                            require_positive_score=False,
                        )
                    except Exception:
                        plan = None
                    if plan is None:
                        plan = self._fallback_plan(
                            states,
                            roles,
                            links,
                            weights,
                            targets,
                        )
                    if plan is not None:
                        roles = plan
                        negotiated = True
                        relay_name = next(
                            (
                                name
                                for name, role in roles.items()
                                if role == "relay"
                            ),
                            None,
                        )
                        if relay_name is not None:
                            link = links.get((relay_name, "ugv_1"))
                            relay_link_loss = (
                                link.loss_prob if link is not None else None
                            )
                        totals["llm_calls"] += 1
                        totals["messages"] += 1
                        totals["bytes"] += 165

            for name in ("SimpleFlight", "SimpleFlight2"):
                target = self._role_target(name, roles[name], states, targets)
                observation = [
                    target[0] - states[name].position[0],
                    target[1] - states[name].position[1],
                    target[2] - states[name].position[2],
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
                        "target": target,
                        "observation": observation,
                    }
                )
                self.world.move_drone(name, output.target, output.speed)

            totals["D"] += loss
            totals["energy"] += self._energy_for_roles(
                states,
                roles,
                targets,
                weights,
            )

        return {
            "llm_calls": totals["llm_calls"],
            "messages": totals["messages"],
            "bytes": totals["bytes"],
            "avg_D": round(totals["D"] / max(steps, 1), 3),
            "avg_energy": round(totals["energy"] / max(steps, 1), 3),
            "relay_link_loss": (
                round(relay_link_loss, 3)
                if relay_link_loss is not None
                else None
            ),
            "roles": dict(roles),
            "steps": steps,
        }
