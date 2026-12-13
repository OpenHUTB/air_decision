from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiment_log import ExperimentLogger


class ExperimentLoggerTest(unittest.TestCase):
    def test_writes_metadata_and_ordered_records(self) -> None:
        logger = ExperimentLogger(
            metadata={"model": "test-model", "seed": 42}
        )
        logger.record("step", {"step": 0, "d_before": 0.7})
        logger.record("step", {"step": 1, "d_after": 0.0})

        with tempfile.TemporaryDirectory() as tmp:
            path = logger.write(Path(tmp))
            data = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(data["metadata"]["model"], "test-model")
        self.assertEqual(data["records"][0]["payload"]["d_before"], 0.7)
        self.assertEqual(data["records"][1]["payload"]["d_after"], 0.0)


if __name__ == "__main__":
    unittest.main()
