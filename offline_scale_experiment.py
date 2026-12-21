from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from channel import ChannelNetwork
from config import default_scenario
from models import AgentState
from scene_fusion import (
    FusionWeights,
    check_hard_constraints,
    estimate_energy,
    score_decision,
)


METHODS = ["proposed", "central_llm", "periodic_full", "fixed_threshold"]
SEEDS = list(range(10))
EPISODES_PER_SEED = 5
MAX_STEPS = 40
SPEED = 2.0


def _names(uav_count: int) -> list[str]:
    return [f"uav_{i}" for i in range(uav_count)]


def _agent(name: str, positions, battery):
    return AgentState(name, "ugv" if name == "ugv_1" else "uav", positions[name], battery[name])


def _role_target(name, role, positions, targets, uavs):
    if role == "search":
        return targets[name]
    if role == "relay":
        other = next(item for item in uavs if item != name)
        a = positions[other]
        b = positions["ugv_1"]
        return [(a[i] + b[i]) / 2.0 for i in range(3)]
    if role == "confirm":
        return targets["ugv_1"]
    return [0.0, 0.0, 30.0]


def _links(positions, scenario, seed, uavs):
    channel = ChannelNetwork(scenario, seed=seed)
    links = {}
    for left in range(len(uavs)):
        for right in range(left + 1, len(uavs)):
            pair = (uavs[left], uavs[right])
            links[pair] = channel.link_state(positions[pair[0]], positions[pair[1]], "A2A")
        pair = (uavs[left], "ugv_1")
        links[pair] = channel.link_state(positions[uavs[left]], positions["ugv_1"], "A2G")
    return links


def run_episode(method, seed, uav_count, weights, scenario=None, max_steps=MAX_STEPS):
    scenario = scenario or default_scenario()
    scenario.obstacles = list(scenario.obstacles) + [(18.0, 1.0, 0.0, 26.0, 9.0, 40.0)]
    rng = random.Random(seed)
    uavs = _names(uav_count)
    positions = {"ugv_1": [0.0, 0.0, 0.0]}
    for index, name in enumerate(uavs):
        positions[name] = [
            -8.0 + index * 10.0,
            rng.uniform(-8.0, 8.0),
            30.0,
        ]
    battery = {name: 100.0 for name in positions}
    targets = {
        name: [positions[name][0] + 32.0, positions[name][1], 30.0]
        for name in uavs
    }
    targets["ugv_1"] = [60.0, 0.0, 0.0]
    roles = {name: "search" for name in uavs}
    roles["ugv_1"] = "confirm"
    negotiated = False
    llm_calls = 0
    messages = 0
    bytes_sent = 0
    d_sum = 0.0
    energy_consumed = 0.0
    relay_link_loss = None
    steps = 0
    success = False

    for step in range(max_steps):
        links = _links(positions, scenario, seed * 1000 + step, uavs)
        if method == "proposed":
            if not negotiated:
                best_score = 0.0
                best_roles = None
                best_uav = None
                for uav in uavs:
                    candidate = dict(roles)
                    candidate[uav] = "relay"
                    states = {name: _agent(name, positions, battery) for name in positions}
                    if check_hard_constraints(states, candidate, weights):
                        continue
                    target = _role_target(uav, "relay", positions, targets, uavs)
                    link = links[(uav, "ugv_1")]
                    link_cost = 0.15 * link.loss_prob + 0.05 * link.delay_ms / 50.0
                    energy = estimate_energy(states[uav], target, weights)
                    score = score_decision(0.7, 165.0, energy, weights, link_cost)
                    if score > best_score:
                        best_score = score
                        best_roles = candidate
                        best_uav = uav
                if best_roles is not None and best_uav is not None:
                    roles = best_roles
                    relay_link_loss = links[(best_uav, "ugv_1")].loss_prob
                    negotiated = True
                    llm_calls += 1
                    messages += 1
                    bytes_sent += 165
        elif method == "central_llm":
            if not negotiated:
                roles[uavs[1 % len(uavs)]] = "relay"
                relay_link_loss = links[(uavs[1 % len(uavs)], "ugv_1")].loss_prob
                negotiated = True
            llm_calls += 1
            messages += len(uavs)
            bytes_sent += len(uavs) * 165
        elif method == "periodic_full":
            messages += len(uavs)
            bytes_sent += len(uavs) * 165
        elif method == "fixed_threshold":
            if not negotiated:
                roles[uavs[1 % len(uavs)]] = "relay"
                relay_link_loss = links[(uavs[1 % len(uavs)], "ugv_1")].loss_prob
                negotiated = True
                llm_calls += 1
                messages += 1
                bytes_sent += 165

        for name in positions:
            target = _role_target(name, roles[name], positions, targets, uavs)
            delta = [target[i] - positions[name][i] for i in range(3)]
            distance = math.dist([0.0, 0.0, 0.0], delta)
            if distance > SPEED:
                scale = SPEED / distance
                delta = [value * scale for value in delta]
            positions[name] = [positions[name][i] + delta[i] for i in range(3)]
            moved = math.dist([0.0, 0.0, 0.0], delta)
            energy_consumed += moved * weights.energy_per_meter
            if name != "ugv_1":
                battery[name] = max(0.0, battery[name] - moved * 0.01)

        steps += 1
        current_d = 0.0 if negotiated else 0.7
        d_sum += current_d
        distances = {
            name: math.dist(positions[name], _role_target(name, roles[name], positions, targets, uavs))
            for name in positions
        }
        success = min(distances.values()) < 2.0
        if success:
            break

    return {
        "method": method,
        "success": success,
        "steps": steps,
        "final_D": current_d,
        "avg_D": round(d_sum / max(steps, 1), 3),
        "llm_calls": llm_calls,
        "messages": messages,
        "bytes": bytes_sent,
        "energy": round(energy_consumed, 3),
        "relay_link_loss": round(relay_link_loss, 3) if relay_link_loss is not None else None,
    }


def summarize(records):
    count = len(records)
    relay = [float(r["relay_link_loss"]) for r in records if r["relay_link_loss"] is not None]
    return {
        "avg_D": round(sum(r["avg_D"] for r in records) / count, 3),
        "avg_llm_calls": round(sum(r["llm_calls"] for r in records) / count, 2),
        "avg_bytes": round(sum(r["bytes"] for r in records) / count, 2),
        "avg_energy": round(sum(r["energy"] for r in records) / count, 3),
        "avg_relay_link_loss": round(sum(relay) / len(relay), 3) if relay else None,
    }


def main():
    weights = FusionWeights(
        w_consistency=0.7,
        w_comm=0.2,
        w_energy=0.1,
        energy_per_meter=0.001,
    )
    scenario = default_scenario()
    rows = []
    for uav_count in (2, 3, 5):
        for method in METHODS:
            records = []
            for seed in SEEDS:
                for episode in range(EPISODES_PER_SEED):
                    records.append(run_episode(method, seed * 100 + episode, uav_count, weights, scenario))
            summary = summarize(records)
            rows.append({"uavs": uav_count, "method": method, **summary})

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "offline_scale_comparison.csv"
    md_path = out_dir / "offline_scale_comparison.md"
    fields = ["uavs", "method", "avg_D", "avg_llm_calls", "avg_bytes", "avg_energy", "avg_relay_link_loss"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})

    lines = ["# 离线 2/3/5 无人机规模对比", ""]
    lines.append("| 规模 | 方法 | 平均 D | LLM 调用 | 字节数 | 平均能耗 | 中继链路丢包 |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in rows:
        relay = row["avg_relay_link_loss"] if row["avg_relay_link_loss"] is not None else "N/A"
        lines.append(
            f"| {row['uavs']} | {row['method']} | {row['avg_D']} | {row['avg_llm_calls']} | "
            f"{row['avg_bytes']} | {row['avg_energy']} | {relay} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
