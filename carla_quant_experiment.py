from __future__ import annotations

import csv
from pathlib import Path

from carla_air_env import CarlaAirWorld
from carla_comparison import CarlaMethodRunner
from config import LLMConfig, default_scenario
from decision import OllamaNegotiator
from policy import PPOControlPolicy
from ppo import PPONetwork, load_ppo_weights
from scene_fusion import FusionWeights


METHODS = ["proposed", "central_llm", "periodic_full", "fixed_threshold"]
SEEDS = [0, 1, 2]
STEPS = 10


def summarize(records: list[dict[str, object]]) -> dict[str, float]:
    count = len(records)
    relay_values = [
        float(record["relay_link_loss"])
        for record in records
        if record.get("relay_link_loss") is not None
    ]
    return {
        "samples": count,
        "avg_steps": round(
            sum(int(record["steps"]) for record in records) / count,
            2,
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
            sum(float(record["avg_energy"]) for record in records) / count,
            3,
        ),
        "avg_relay_link_loss": (
            round(sum(relay_values) / len(relay_values), 3)
            if relay_values
            else None
        ),
    }


def run_quant(
    runner: CarlaMethodRunner,
    seeds: list[int] = SEEDS,
    steps: int = STEPS,
    weights: FusionWeights | None = None,
    scenario=None,
    run_kwargs: dict | None = None,
) -> dict[str, object]:
    weights = weights or FusionWeights(
        w_consistency=0.6,
        w_comm=0.25,
        w_energy=0.15,
        energy_per_meter=0.005,
    )
    rows: list[dict[str, object]] = []
    for method in METHODS:
        records = [
            runner.run(
                method,
                steps=steps,
                weights=weights,
                scenario=scenario,
                **(run_kwargs or {}),
            )
            for _ in seeds
        ]
        rows.append({"name": method, **summarize(records)})
    return {"methods": rows}


def write_report(
    report: dict[str, object],
    results_dir: Path | None = None,
) -> tuple[Path, Path]:
    results_dir = results_dir or (Path(__file__).parent / "results")
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / "carla_method_comparison.csv"
    md_path = results_dir / "carla_method_comparison.md"

    fields = [
        "name",
        "samples",
        "avg_steps",
        "avg_D",
        "avg_llm_calls",
        "avg_messages",
        "avg_bytes",
        "avg_energy",
        "avg_relay_link_loss",
    ]
    rows = report["methods"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})

    lines = [
        "# CarlaAir 四种高层通信/决策方法对比",
        "",
        "| 方法 | 样本 | 平均步数 | 平均 D | LLM 调用 | 消息数 | 字节数 | 平均能耗 | 中继链路平均丢包 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        relay = (
            row["avg_relay_link_loss"]
            if row["avg_relay_link_loss"] is not None
            else "N/A"
        )
        lines.append(
            f"| {row['name']} | {row['samples']} | {row['avg_steps']} | "
            f"{row['avg_D']} | {row['avg_llm_calls']} | {row['avg_messages']} | "
            f"{row['avg_bytes']} | {row['avg_energy']} | {relay} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def main() -> None:
    world = CarlaAirWorld(
        drone_names=("SimpleFlight", "SimpleFlight2"),
    )
    world.connect()
    world.spawn_test_vehicle()
    world.takeoff_all()

    network = PPONetwork(9, 3, 64, seed=0)
    load_ppo_weights(network, Path(__file__).parent / "models" / "ppo_0.npz")
    policy = PPOControlPolicy(network)
    runner = CarlaMethodRunner(
        world,
        policy,
        OllamaNegotiator(LLMConfig()),
    )

    try:
        report = run_quant(
            runner,
            weights=FusionWeights(
                w_consistency=0.7,
                w_comm=0.2,
                w_energy=0.1,
                energy_per_meter=0.001,
            ),
            scenario=default_scenario(),
        )
    finally:
        world.land_all()
        world.destroy_test_vehicle()

    csv_path, md_path = write_report(report)
    print(f"csv: {csv_path}")
    print(f"md: {md_path}")


if __name__ == "__main__":
    main()

