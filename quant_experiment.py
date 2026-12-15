from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from channel import ChannelNetwork
from config import default_scenario
from decision import build_intent, consistency_loss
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


def _midpoint(a: list[float], b: list[float]) -> list[float]:
    return [round((a[i] + b[i]) / 2.0, 2) for i in range(3)]


def _role_target(
    name: str,
    role: str,
    positions: dict[str, list[float]],
    targets: dict[str, list[float]],
    confirm_target: list[float],
    base: list[float],
) -> list[float]:
    if role == "search":
        return targets[name]
    if role == "relay":
        other = "uav_b" if name == "uav_a" else "uav_a"
        return _midpoint(positions[other], positions["ugv_1"])
    if role == "confirm":
        return confirm_target
    return base


def _link_states(
    positions: dict[str, list[float]],
    scenario,
    seed: int,
) -> dict[tuple[str, str], object]:
    channel = ChannelNetwork(scenario, seed=seed)
    pairs = [
        (("uav_a", "uav_b"), "A2A"),
        (("uav_a", "ugv_1"), "A2G"),
        (("uav_b", "ugv_1"), "A2G"),
    ]
    return {
        pair: channel.link_state(
            positions[pair[0]],
            positions[pair[1]],
            link_type,
        )
        for pair, link_type in pairs
    }


def _current_d(
    states: dict[str, AgentState],
    roles: dict[str, str],
    targets: dict[str, list[float]],
    negotiated: bool,
) -> float:
    a = states["uav_a"]
    b = states["uav_b"]
    if negotiated:
        joint = tuple(targets["uav_a"])
        intent_a = build_intent(a, joint, roles["uav_a"], "joint_rescue")
        intent_b = build_intent(b, joint, roles["uav_b"], "joint_rescue")
    else:
        intent_a = build_intent(a, tuple(targets["uav_a"]), "search", "a")
        intent_b = build_intent(b, tuple(targets["uav_b"]), "search", "b")
    return consistency_loss(intent_a, intent_b)[0]


def run_episode(
    method: str,
    seed: int,
    weights: FusionWeights,
    scenario=None,
    max_steps: int = MAX_STEPS,
) -> dict[str, object]:
    scenario = scenario or default_scenario()
    rng = random.Random(seed)
    positions = {
        "uav_a": [rng.uniform(-5.0, 5.0), rng.uniform(-5.0, 5.0), 30.0],
        "uav_b": [rng.uniform(55.0, 65.0), rng.uniform(5.0, 15.0), 30.0],
        "ugv_1": [rng.uniform(-5.0, 5.0), rng.uniform(-5.0, 5.0), 0.0],
    }
    battery = {"uav_a": 100.0, "uav_b": 100.0, "ugv_1": 100.0}
    targets = {
        "uav_a": list(scenario.targets[0]),
        "uav_b": list(scenario.targets[1]),
        "ugv_1": list(scenario.targets[2]),
    }
    confirm_target = list(scenario.targets[2])
    base = [0.0, 0.0, 0.0]
    roles = {"uav_a": "search", "uav_b": "search", "ugv_1": "confirm"}
    negotiated = False

    llm_calls = 0
    messages = 0
    bytes_sent = 0
    d_sum = 0.0
    energy_consumed = 0.0
    relay_link_loss: float | None = None
    steps = 0
    success = False

    for step in range(max_steps):
        states = {
            name: AgentState(
                name,
                "ugv" if name == "ugv_1" else "uav",
                positions[name],
                battery[name],
            )
            for name in positions
        }
        links = _link_states(positions, scenario, seed * 1000 + step)

        if method == "proposed":
            if not negotiated:
                best_score = 0.0
                best_roles: dict[str, str] | None = None
                best_uav: str | None = None
                best_target: list[float] | None = None
                for uav in ("uav_a", "uav_b"):
                    for new_role in ("relay", "confirm", "return"):
                        candidate_roles = dict(roles)
                        candidate_roles[uav] = new_role
                        if check_hard_constraints(
                            states,
                            candidate_roles,
                            weights,
                        ):
                            continue
                        candidate_target = _role_target(
                            uav,
                            new_role,
                            positions,
                            targets,
                            confirm_target,
                            base,
                        )
                        link = links[(uav, "ugv_1")]
                        link_cost = (
                            0.15 * link.loss_prob
                            + 0.05 * link.delay_ms / 50.0
                        )
                        delta_d = 0.7
                        energy = estimate_energy(
                            states[uav],
                            candidate_target,
                            weights,
                        )
                        score = score_decision(
                            delta_d,
                            165.0,
                            energy,
                            weights,
                            link_cost,
                        )
                        if score > best_score:
                            best_score = score
                            best_roles = candidate_roles
                            best_uav = uav
                            best_target = candidate_target
                if best_roles is not None and best_uav is not None:
                    roles = best_roles
                    relay_link_loss = links[(best_uav, "ugv_1")].loss_prob
                    llm_calls += 1
                    messages += 1
                    bytes_sent += 165
                    negotiated = True
        elif method == "central_llm":
            roles["uav_b"] = "relay"
            relay_link_loss = links[("uav_b", "ugv_1")].loss_prob
            negotiated = True
            llm_calls += 1
            messages += 2
            bytes_sent += 330
        elif method == "periodic_full":
            messages += 2
            bytes_sent += 330
        elif method == "fixed_threshold":
            if not negotiated and _current_d(
                states,
                roles,
                targets,
                negotiated,
            ) > 0.5:
                roles["uav_b"] = "relay"
                relay_link_loss = links[("uav_b", "ugv_1")].loss_prob
                negotiated = True
                llm_calls += 1
                messages += 1
                bytes_sent += 165

        for name in positions:
            target = _role_target(
                name,
                roles[name],
                positions,
                targets,
                confirm_target,
                base,
            )
            delta = [target[i] - positions[name][i] for i in range(3)]
            distance = math.dist([0.0, 0.0, 0.0], delta)
            if distance > SPEED:
                scale = SPEED / distance
                delta = [value * scale for value in delta]
            positions[name] = [
                positions[name][i] + delta[i] for i in range(3)
            ]
            moved = math.dist([0.0, 0.0, 0.0], delta)
            energy_consumed += moved * weights.energy_per_meter
            if name != "ugv_1":
                battery[name] = max(
                    0.0,
                    battery[name] - moved * 0.01,
                )

        steps += 1
        current_d = _current_d(states, roles, targets, negotiated)
        d_sum += current_d
        distances = {
            name: math.dist(
                positions[name],
                _role_target(
                    name,
                    roles[name],
                    positions,
                    targets,
                    confirm_target,
                    base,
                ),
            )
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
        "relay_link_loss": (
            round(relay_link_loss, 3)
            if relay_link_loss is not None
            else None
        ),
        "roles": dict(roles),
    }


def summarize(records: list[dict[str, object]]) -> dict[str, float]:
    count = len(records)
    return {
        "samples": count,
        "success_rate": round(
            sum(bool(record["success"]) for record in records) / count,
            3,
        ),
        "avg_steps": round(
            sum(int(record["steps"]) for record in records) / count,
            2,
        ),
        "avg_final_D": round(
            sum(float(record["final_D"]) for record in records) / count,
            3,
        ),
        "avg_D": round(
            sum(float(record["avg_D"]) for record in records) / count,
            3,
        ),
        "avg_llm_calls": round(
            sum(int(record["llm_calls"]) for record in records) / count,
            2,
        ),
        "avg_messages": round(
            sum(int(record["messages"]) for record in records) / count,
            2,
        ),
        "avg_bytes": round(
            sum(int(record["bytes"]) for record in records) / count,
            2,
        ),
        "avg_energy": round(
            sum(float(record["energy"]) for record in records) / count,
            3,
        ),
        "avg_relay_link_loss": (
            round(
                sum(
                    float(record["relay_link_loss"])
                    for record in records
                    if record["relay_link_loss"] is not None
                )
                / max(
                    1,
                    sum(
                        1
                        for record in records
                        if record["relay_link_loss"] is not None
                    ),
                ),
                3,
            )
            if any(
                record["relay_link_loss"] is not None for record in records
            )
            else None
        ),
    }


def run_comparison(
    methods: list[str] = METHODS,
    seeds: list[int] = SEEDS,
    episodes_per_seed: int = EPISODES_PER_SEED,
    weights: FusionWeights | None = None,
    scenario=None,
    max_steps: int = MAX_STEPS,
) -> dict[str, object]:
    weights = weights or FusionWeights(
        w_consistency=0.6,
        w_comm=0.25,
        w_energy=0.15,
        energy_per_meter=0.005,
    )
    rows: list[dict[str, object]] = []
    for method in methods:
        records: list[dict[str, object]] = []
        for seed in seeds:
            for episode in range(episodes_per_seed):
                records.append(
                    run_episode(
                        method,
                        seed * 100 + episode,
                        weights,
                        scenario,
                        max_steps,
                    )
                )
        rows.append({"name": method, **summarize(records)})
    return {"methods": rows, "weights": weights}


def write_report(
    report: dict[str, object],
    results_dir: Path | None = None,
) -> tuple[Path, Path]:
    results_dir = results_dir or (Path(__file__).parent / "results")
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / "method_comparison.csv"
    md_path = results_dir / "method_comparison.md"

    rows = report["methods"]
    fields = [
        "name",
        "samples",
        "success_rate",
        "avg_steps",
        "avg_final_D",
        "avg_D",
        "avg_llm_calls",
        "avg_messages",
        "avg_bytes",
        "avg_energy",
        "avg_relay_link_loss",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})

    lines = [
        "# 四种高层通信/决策方法离线对比",
        "",
        "| 方法 | 样本 | 成功率 | 平均步数 | 平均最终 D | 平均 D | LLM 调用 | 消息数 | 字节数 | 平均能耗 | 中继链路平均丢包 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['samples']} | {row['success_rate']} | "
            f"{row['avg_steps']} | {row['avg_final_D']} | {row['avg_D']} | "
            f"{row['avg_llm_calls']} | {row['avg_messages']} | {row['avg_bytes']} | "
            f"{row['avg_energy']} | "
            f"{row['avg_relay_link_loss'] if row['avg_relay_link_loss'] is not None else 'N/A'} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def main() -> None:
    report = run_comparison()
    csv_path, md_path = write_report(report)
    print(f"csv: {csv_path}")
    print(f"md: {md_path}")


if __name__ == "__main__":
    main()

