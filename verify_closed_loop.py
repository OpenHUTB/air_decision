from __future__ import annotations

import json
from pathlib import Path


def distance(a: list[float], b: list[float]) -> float:
    return sum((a[i] - b[i]) ** 2 for i in range(3)) ** 0.5


def main() -> None:
    logs = sorted(
        (Path(__file__).parent / "logs").glob("closed_loop_*.json"),
        key=lambda path: path.stat().st_mtime,
    )
    if not logs:
        raise SystemExit("no closed_loop log found")
    data = json.loads(logs[-1].read_text(encoding="utf-8"))
    steps = [
        record["payload"]
        for record in data["records"]
        if record["category"] == "step"
    ]
    if not steps:
        raise SystemExit("no step records")

    negotiated = [step for step in steps if step.get("llm")]
    if len(negotiated) != 1:
        raise SystemExit(f"expected one negotiation, got {len(negotiated)}")
    event = negotiated[0]
    if not event["llm"]["role_changes"]:
        raise SystemExit("LLM returned no role changes")
    roles = {
        change["agent"]: change["new_role"]
        for change in event["llm"]["role_changes"]
    }
    if set(roles.values()) <= {"search"}:
        raise SystemExit("role changes did not change any role")
    if event["consistency_after"] >= event["consistency_before"]:
        raise SystemExit("consistency loss did not decrease")

    first = steps[0]["positions"]
    last = steps[-1]["positions"]
    if distance(first["SimpleFlight"], last["SimpleFlight"]) < 1.0:
        raise SystemExit("SimpleFlight did not move")
    if distance(first["SimpleFlight2"], last["SimpleFlight2"]) < 1.0:
        raise SystemExit("SimpleFlight2 did not move")
    if distance(first["ugv_1"], last["ugv_1"]) < 1.0:
        raise SystemExit("ground vehicle did not move")

    print(f"closed-loop verification passed: {logs[-1]}")


if __name__ == "__main__":
    main()
