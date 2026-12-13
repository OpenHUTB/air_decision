from __future__ import annotations


def summarize(records):
    count = len(records)
    return {
        "success_rate": sum(r["success"] for r in records) / count,
        "avg_D": sum(r["D"] for r in records) / count,
        "avg_messages": sum(r["messages"] for r in records) / count,
        "avg_bytes": sum(r["bytes"] for r in records) / count,
        "avg_llm_calls": sum(r["llm_calls"] for r in records) / count,
    }
