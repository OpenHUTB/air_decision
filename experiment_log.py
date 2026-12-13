from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


class ExperimentLogger:
    """按写入顺序记录元数据和实验事件，并输出到 JSON 文件。"""

    def __init__(self, metadata: dict[str, object]):
        self.metadata = dict(metadata)
        self.records: list[dict[str, object]] = []

    def record(
        self,
        category: str,
        payload: dict[str, object],
    ) -> None:
        self.records.append(
            {
                "index": len(self.records),
                "category": category,
                "payload": payload,
            }
        )

    def write(self, log_dir: Path) -> Path:
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / (
            "closed_loop_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + ".json"
        )
        path.write_text(
            json.dumps(
                {
                    "metadata": self.metadata,
                    "records": self.records,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return path
