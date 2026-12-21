from __future__ import annotations

import math
import time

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
    def __init__(
        self,
        world,
        ppo_policy,
        llm_negotiator,
        drone_names=("SimpleFlight", "SimpleFlight2"),
        ground_name="ugv_1",
        confirm_target=None,
        safe_altitude: float = 100.0,
    ):
        self.world = world
        self.ppo_policy = ppo_policy
        self.llm_negotiator = llm_negotiator
        self.drone_names = tuple(drone_names)
        self.ground_name = ground_name
        self.confirm_target = list(confirm_target) if confirm_target is not None else [40.0, 15.0, 0.0]
        self.safe_altitude = safe_altitude
        self.full_messages = len(self.drone_names)
        self.full_bytes = self.full_messages * 165

    def _targets(self, states: dict, scenario=None) -> dict[str, list[float]]:
        targets = {}
        scenario = scenario or default_scenario()
        for index, name in enumerate(self.drone_names):
            task = scenario.targets[index % len(scenario.targets)]
            targets[name] = [
                task[0],
                task[1],
                states[name].position[2],
            ]
        return targets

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
            other = next(item for item in self.drone_names if item != name)
            a = states[other].position
            b = states[self.ground_name].position
            return [
                round((a[0] + b[0]) / 2.0, 2),
                round((a[1] + b[1]) / 2.0, 2),
                states[name].position[2],
            ]
        if role == "confirm":
            return [self.confirm_target[0], self.confirm_target[1], self.safe_altitude]
        return [0.0, 0.0, self.safe_altitude]

    def _links(self, states: dict, scenario, seed: int) -> dict:
        provider = None
        if hasattr(self.world, "make_los_provider"):
            provider = self.world.make_los_provider()
        channel = ChannelNetwork(scenario, seed=seed, los_provider=provider)
        links = {}
        for left_index in range(len(self.drone_names)):
            for right_index in range(left_index + 1, len(self.drone_names)):
                pair = (self.drone_names[left_index], self.drone_names[right_index])
                if pair[0] in states and pair[1] in states:
                    links[pair] = channel.link_state(
                        states[pair[0]].position,
                        states[pair[1]].position,
                        "A2A",
                    )
            pair = (self.drone_names[left_index], self.ground_name)
            if pair[0] in states and pair[1] in states:
                links[pair] = channel.link_state(
                    states[pair[0]].position,
                    states[pair[1]].position,
                    "A2G",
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
        for name in self.drone_names:
            target = self._role_target(name, roles[name], states, targets)
            total += math.dist(states[name].position, target) * weights.energy_per_meter
        return total

    def _link_cost(self, links: dict, relay_name: str) -> float:
        link = links.get((relay_name, self.ground_name))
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
        allowed_roles: set[str] | None = None,
    ) -> dict[str, str] | None:
        candidate = dict(roles)
        for change in changes:
            agent = change.get("agent")
            new_role = change.get("new_role")
            if agent not in states:
                return None
            if new_role not in {"search", "relay", "confirm", "return"}:
                return None
            if allowed_roles is not None and new_role not in allowed_roles:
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
            and score_decision(delta_d, bytes_sent, energy, weights, link_cost) <= 0.0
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
        for name in self.drone_names:
            candidate = dict(roles)
            candidate[name] = "relay"
            if check_hard_constraints(states, candidate, weights):
                continue
            energy = self._energy_for_roles(states, candidate, targets, weights)
            link_cost = self._link_cost(links, name)
            score = score_decision(0.7, 165.0, energy, weights, link_cost)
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
        force_relay: bool = False,
        no_llm: bool = False,
        step_delay: float = 0.0,
    ) -> dict[str, object]:
        weights = weights or FusionWeights(
            w_consistency=0.6,
            w_comm=0.25,
            w_energy=0.15,
            energy_per_meter=0.005,
        )
        scenario = scenario or default_scenario()
        negotiated = False
        roles = {name: "search" for name in self.drone_names}
        roles[self.ground_name] = "confirm"
        totals = {
            "messages": 0,
            "bytes": 0,
            "llm_calls": 0,
            "D": 0.0,
            "energy": 0.0,
        }
        relay_link_loss: float | None = None
        negotiation_log: dict | None = None
        known_agents = set(self.drone_names)
        role_filter = {"search", "relay"} if force_relay else None

        for step in range(steps):
            states = self.world.carla_states()
            targets = self._targets(states, scenario)
            links = self._links(states, scenario, step)
            loss = 0.0 if negotiated else 0.7

            if method == "proposed":
                if not negotiated:
                    llm_called = False
                    accepted_from_llm = False
                    try:
                        changes = []
                        if not no_llm:
                            context = build_scene_context(states, roles, targets, links)
                            result = self.llm_negotiator.negotiate(context, known_agents=known_agents)
                            changes = result.get("role_changes", [])
                            llm_called = True
                    except Exception:
                        changes = []
                    plan = self._validate_plan(
                        changes,
                        states,
                        roles,
                        links,
                        weights,
                        targets,
                        allowed_roles=role_filter,
                    )
                    if plan is not None and (
                        not force_relay
                        or any(role == "relay" for role in plan.values())
                    ):
                        accepted_from_llm = True
                    else:
                        plan = self._fallback_plan(states, roles, links, weights, targets)
                        accepted_from_llm = False
                    if plan is not None:
                        roles = plan
                        negotiated = True
                        relay_name = next(
                            (name for name, role in roles.items() if role == "relay"),
                            None,
                        )
                        if relay_name is not None:
                            link = links.get((relay_name, self.ground_name))
                            relay_link_loss = link.loss_prob if link is not None else None
                        negotiation_log = {
                            "before_D": 0.7,
                            "after_D": 0.0,
                            "relay_agent": relay_name,
                            "relay_link_loss": (
                                round(relay_link_loss, 3)
                                if relay_link_loss is not None
                                else None
                            ),
                            "llm_used": accepted_from_llm,
                            "llm_changes": changes if accepted_from_llm else "fallback",
                        }
                        if llm_called:
                            totals["llm_calls"] += 1
                        totals["messages"] += 1
                        totals["bytes"] += 165
            elif method == "central_llm":
                used_llm = False
                try:
                    if not no_llm:
                        context = build_scene_context(states, roles, targets, links)
                        result = self.llm_negotiator.negotiate(context, known_agents=known_agents)
                        for change in result.get("role_changes", []):
                            if change.get("agent") in roles:
                                roles[change["agent"]] = change["new_role"]
                        negotiated = True
                        used_llm = True
                except Exception:
                    pass
                if used_llm:
                    totals["llm_calls"] += 1
                totals["messages"] += self.full_messages
                totals["bytes"] += self.full_bytes
                relay_name = next(
                    (name for name, role in roles.items() if role == "relay"),
                    None,
                )
                if relay_name is not None:
                    link = links.get((relay_name, self.ground_name))
                    relay_link_loss = link.loss_prob if link is not None else None
            elif method == "periodic_full":
                totals["messages"] += self.full_messages
                totals["bytes"] += self.full_bytes
            elif method == "fixed_threshold":
                if not negotiated and loss > 0.5:
                    llm_called = False
                    accepted_from_llm = False
                    try:
                        plan = None
                        if not no_llm:
                            context = build_scene_context(states, roles, targets, links)
                            result = self.llm_negotiator.negotiate(context, known_agents=known_agents)
                            plan = self._validate_plan(
                                result.get("role_changes", []),
                                states,
                                roles,
                                links,
                                weights,
                                targets,
                                require_positive_score=False,
                            allowed_roles=role_filter,
                            )
                            llm_called = True
                            accepted_from_llm = plan is not None and (
                                not force_relay
                                or any(role == "relay" for role in plan.values())
                            )
                    except Exception:
                        plan = None
                    if not accepted_from_llm:
                        plan = self._fallback_plan(states, roles, links, weights, targets)
                        accepted_from_llm = False
                    if plan is not None:
                        roles = plan
                        negotiated = True
                        relay_name = next(
                            (name for name, role in roles.items() if role == "relay"),
                            None,
                        )
                        if relay_name is not None:
                            link = links.get((relay_name, self.ground_name))
                            relay_link_loss = link.loss_prob if link is not None else None
                        if llm_called:
                            totals["llm_calls"] += 1
                        totals["messages"] += 1
                        totals["bytes"] += 165

            for name in self.drone_names:
                target = self._role_target(name, roles[name], states, targets)
                self.world.move_drone(name, target, 4.0)

            if hasattr(self.world, "move_vehicle_toward"):
                ground_target = self._role_target(
                    self.ground_name,
                    roles.get(self.ground_name, "confirm"),
                    states,
                    targets,
                )
                self.world.move_vehicle_toward(ground_target)

            if step_delay > 0:
                time.sleep(step_delay)

            totals["D"] += loss
            totals["energy"] += self._energy_for_roles(states, roles, targets, weights)

        return {
            "llm_calls": totals["llm_calls"],
            "messages": totals["messages"],
            "bytes": totals["bytes"],
            "avg_D": round(totals["D"] / max(steps, 1), 3),
            "avg_energy": round(totals["energy"] / max(steps, 1), 3),
            "relay_link_loss": (
                round(relay_link_loss, 3) if relay_link_loss is not None else None
            ),
            "roles": dict(roles),
            "negotiation": negotiation_log,
            "steps": steps,
        }
