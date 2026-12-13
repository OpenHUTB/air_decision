from __future__ import annotations

import unittest

from methods import MockNegotiator, decide


class MethodsTest(unittest.TestCase):
    def test_proposed_method_calls_llm_only_once(self) -> None:
        negotiator = MockNegotiator()
        result = decide(
            "proposed",
            {"SimpleFlight": [0.0, 0.0, 0.0]},
            {"SimpleFlight": [10.0, 0.0, 0.0]},
            {"SimpleFlight": "search"},
            loss=0.7,
            hard_violation=False,
            negotiator=negotiator,
        )

        self.assertEqual(result.llm_calls, 1)
        self.assertEqual(result.roles["SimpleFlight"], "relay")


if __name__ == "__main__":
    unittest.main()
