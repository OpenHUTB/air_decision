from __future__ import annotations

import unittest

from config import LLMConfig
from decision import OllamaNegotiator, parse_role_changes


class RoleChangeParsingTest(unittest.TestCase):
    def test_accepts_known_agent_and_role(self) -> None:
        result = parse_role_changes(
            '{"role_changes": [{"agent": "SimpleFlight", '
            '"new_role": "relay"}]}',
            known_agents={"SimpleFlight", "SimpleFlight2"},
        )

        self.assertEqual(
            result,
            {
                "role_changes": [
                    {"agent": "SimpleFlight", "new_role": "relay"}
                ]
            },
        )

    def test_rejects_unknown_agent(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown agent"):
            parse_role_changes(
                '{"role_changes": [{"agent": "uav_a", '
                '"new_role": "relay"}]}',
                known_agents={"SimpleFlight", "SimpleFlight2"},
            )


class OllamaNegotiatorTest(unittest.TestCase):
    def test_sends_fixed_model_request_and_returns_validated_roles(self) -> None:
        captured = {}

        def fake_transport(url: str, payload: dict) -> dict:
            captured["url"] = url
            captured["payload"] = payload
            return {
                "message": {
                    "content": (
                        '{"role_changes": [{"agent": "SimpleFlight", '
                        '"new_role": "relay"}]}'
                    )
                }
            }

        negotiator = OllamaNegotiator(
            LLMConfig(model="test-model"),
            transport=fake_transport,
        )
        result = negotiator.negotiate(
            {"consistency_loss": 0.7},
            known_agents={"SimpleFlight", "SimpleFlight2"},
        )

        self.assertEqual(
            result,
            {
                "role_changes": [
                    {"agent": "SimpleFlight", "new_role": "relay"}
                ]
            },
        )
        self.assertEqual(captured["payload"]["model"], "test-model")
        self.assertEqual(captured["payload"]["options"]["temperature"], 0.0)
        self.assertFalse(captured["payload"]["stream"])

    def test_retries_after_unknown_agent(self) -> None:
        calls = []

        def fake_transport(url: str, payload: dict) -> dict:
            calls.append(payload)
            if len(calls) == 1:
                content = '{"role_changes": [{"agent": "uav_a", "new_role": "relay"}]}'
            else:
                content = (
                    '{"role_changes": [{"agent": "SimpleFlight", '
                    '"new_role": "relay"}]}'
                )
            return {"message": {"content": content}}

        negotiator = OllamaNegotiator(
            LLMConfig(model="test-model", max_retries=2),
            transport=fake_transport,
        )
        result = negotiator.negotiate(
            {"consistency_loss": 0.7},
            known_agents={"SimpleFlight", "SimpleFlight2"},
        )

        self.assertEqual(len(calls), 2)
        self.assertEqual(
            result["role_changes"][0]["agent"],
            "SimpleFlight",
        )


if __name__ == "__main__":
    unittest.main()
