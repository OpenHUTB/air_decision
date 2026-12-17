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
UAVS = ["uav_a", "uav_b", "uav_c"]


def _midpoint(a: list[float], b: list[float]) -> list[float]:
    return [round((a[i] + b[i]) / 2.0, 2) for i in range(3)]


def _role_target(
    name: str,
    role: str,
    positions: dict[str, list[float]],
    targets: dict[str, list[float]],
) -> list[float]:
    if role == "search":
        return targets[name]
    if role == "relay":
        other = next(item for item in UAVS if item != name)
        return _midpoint(positions[other], positions["ugv_1"])
    if role == "confirm":
        return targets["ugv_1"]
    return [0.0, 0.0, 30.0]


def _link_states(positions, scenario, seed):
    channel = ChannelNetwork(scenario, seed=seed)
    links = {}
    for left in range(len(UAVS)):
        for right in range(left + 1, len(UAVS)):
            pair = (UAVS[left], UAVS[right])
            links[pair] = channel.link_state(
                positions[pair[0]], positions[pair[1]], "A2A"
            )
        pair = (UAVS[left], "ugv_1")
        links[pair] = channel.link_state(
            positions[UAVS[left]], positions["ugv_1"], "A2G"
        )
    return links


def run_episode(
    method: str,
    seed: int,
    weights: FusionWeights,
    scenario=None,
    max_steps: int = MAX_STEPS,
) -> dict[str, object]:
    scenario = scenario or default_scenario()
    scenario.obstacles = list(scenario.obstacles) + [(18.0, 1.0, 0.0, 26.0, 9.0, 40.0)]
    rng = random.Random(seed)
    positions = {
        "uav_a": [rng.uniform(-5, 5), rng.uniform(-5, 5), 30.0],
        "uav_b": [60.0, 10.0, 30.0],
        "uav_c": [rng.uniform(20, 30), rng.uniform(45, 55), 30.0],
        "ugv_1": [0.0, 0.0, 0.0],
    }
    battery = {name: 100.0 for name in positions}
    targets = {
        "uav_a": [30.0, 20.0, 0.0],
        "uav_b": [50.0, 40.0, 0.0],
        "uav_c": [35.0, 25.0, 0.0],
        "ugv_1": [40.0, 15.0, 0.0],
    }
    roles = {name: "search" for name in UAVS}
    roles["ugv_1"] = "confirm"
    negotiated = False

    llm_calls = 0
    messages = 0
    bytes_sent = 0
    d_sum = 0.0
    energy_consumed = 0.0
    relay_link_loss: float | None = None
    relay_agent: str | None = None
    steps = 0
    success = False

    for step in range(max_steps):
        links = _link_states(positions, scenario, seed * 1000 + step)

        if method == "proposed":
            if not negotiated:
                best_score = 0.0
                best_roles: dict[str, str] | None = None
                best_uav: str | None = None
                for uav in UAVS:
                    candidate = dict(roles)
                    candidate[uav] = "relay"
                    if check_hard_constraints(
                        {name: _agent(name, positions, battery) for name in positions},
                        candidate,
                        weights,
                    ):
                        continue
                    target = _role_target(uav, "relay", positions, targets)
                    link = links[(uav, "ugv_1")]
                    link_cost = 0.15 * link.loss_prob + 0.05 * link.delay_ms / 50.0
                    energy = estimate_energy(
                        _agent(uav, positions, battery),
                        target,
                        weights,
                    )
                    score = score_decision(
                        0.7,
                        165.0,
                        energy,
                        weights,
                        link_cost,
                    )
                    if score > best_score:
                        best_score = score
                        best_roles = candidate
                        best_uav = uav
                if best_roles is not None and best_uav is not None:
                    roles = best_roles
                    relay_agent = best_uav
                    relay_link_loss = links[(best_uav, "ugv_1")].loss_prob
                    negotiated = True
                    llm_calls += 1
                    messages += 1
                    bytes_sent += 165
        elif method == "central_llm":
            if not negotiated:
                roles["uav_b"] = "relay"
                relay_agent = "uav_b"
                relay_link_loss = links[("uav_b", "ugv_1")].loss_prob
                negotiated = True
            llm_calls += 1
            messages += 3
            bytes_sent += 495
        elif method == "periodic_full":
            messages += 3
            bytes_sent += 495
        elif method == "fixed_threshold":
            if not negotiated:
                roles["uav_b"] = "relay"
                relay_agent = "uav_b"
                relay_link_loss = links[("uav_b", "ugv_1")].loss_prob
                negotiated = True
                llm_calls += 1
                messages += 1
                bytes_sent += 165

        for name in positions:
            target = _role_target(name, roles[name], positions, targets)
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
            name: math.dist(positions[name], _role_target(name, roles[name], positions, targets))
            for name in positions
        }
        success = min(distances.values()) < 2.0
        if success:
            break

    return {
        "method": method,
        "seed": seed,
        "success": success,
        "steps": steps,
        "final_D": current_d,
        "avg_D": round(d_sum / max(steps, 1), 3),
        "llm_calls": llm_calls,
        "messages": messages,
        "bytes": bytes_sent,
        "energy": round(energy_consumed, 3),
        "relay_link_loss": round(relay_link_loss, 3) if relay_link_loss is not None else None,
        "relay_agent": relay_agent,
        "roles": dict(roles),
    }


def _agent(name: str, positions, battery):
    return AgentState(name, "ugv" if name == "ugv_1" else "uav", positions[name], battery[name])


def summarize(records: list[dict[str, object]]) -> dict[str, float]:
    count = len(records)
    relay_values = [
        float(record["relay_link_loss"])
        for record in records
        if record.get("relay_link_loss") is not None
    ]
    return {
        "samples": count,
        "success_rate": round(sum(bool(record["success"]) for record in records) / count, 3),
        "avg_steps": round(sum(int(record["steps"]) for record in records) / count, 2),
        "avg_final_D": round(sum(float(record["final_D"]) for record in records) / count, 3),
        "avg_D": round(sum(float(record["avg_D"]) for record in records) / count, 3),
        "avg_llm_calls": round(sum(int(record["llm_calls"]) for record in records) / count, 2),
        "avg_messages": round(sum(int(record["messages"]) for record in records) / count, 2),
        "avg_bytes": round(sum(int(record["bytes"]) for record in records) / count, 2),
        "avg_energy": round(sum(float(record["energy"]) for record in records) / count, 3),
        "avg_relay_link_loss": (
            round(sum(relay_values) / len(relay_values), 3) if relay_values else None
        ),
    }


def run_comparison(
    methods: list[str] = METHODS,
    seeds: list[int] = SEEDS,
    episodes_per_seed: int = EPISODES_PER_SEED,
    weights: FusionWeights | None = None,
) -> dict[str, object]:
    weights = weights or FusionWeights(
        w_consistency=0.7,
        w_comm=0.2,
        w_energy=0.1,
        energy_per_meter=0.001,
    )
    rows = []
    for method in methods:
        records = []
        for seed in seeds:
            for episode in range(episodes_per_seed):
                records.append(run_episode(method, seed * 100 + episode, weights))
        rows.append({"name": method, **summarize(records)})
    return {"methods": rows, "agents": 4}


def write_report(report: dict[str, object], results_dir: Path | None = None):
    results_dir = results_dir or (Path(__file__).parent / "results")
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / "conflict_comparison.csv"
    md_path = results_dir / "conflict_comparison.md"
    fields = [
        "name", "samples", "success_rate", "avg_steps", "avg_final_D", "avg_D",
        "avg_llm_calls", "avg_messages", "avg_bytes", "avg_energy", "avg_relay_link_loss",
    ]
    rows = report["methods"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})

    lines = [
        "# 3 无人机 + 1 无人车冲突场景对比",
        "",
        "| 方法 | 样本 | 成功率 | 平均步数 | 平均最终 D | 平均 D | LLM 调用 | 消息数 | 字节数 | 平均能耗 | 中继链路平均丢包 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        relay = row["avg_relay_link_loss"] if row["avg_relay_link_loss"] is not None else "N/A"
        lines.append(
            f"| {row['name']} | {row['samples']} | {row['success_rate']} | {row['avg_steps']} | "
            f"{row['avg_final_D']} | {row['avg_D']} | {row['avg_llm_calls']} | {row['avg_messages']} | "
            f"{row['avg_bytes']} | {row['avg_energy']} | {relay} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def main():
    report = run_comparison()
    csv_path, md_path = write_report(report)
    print(f"csv: {csv_path}")
    print(f"md: {md_path}")


if __name__ == "__main__":
    main()
