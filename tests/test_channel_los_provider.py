from __future__ import annotations

import unittest

from channel import ChannelNetwork
from config import default_scenario


class ChannelLosProviderTest(unittest.TestCase):
    def test_channel_uses_los_provider_for_nlos_link(self) -> None:
        channel = ChannelNetwork(
            default_scenario(),
            seed=0,
            los_provider=lambda src, dst: False,
        )

        state = channel.link_state(
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            "A2G",
        )

        self.assertFalse(state.los)
        self.assertGreater(state.loss_prob, 0.05)

    def test_channel_falls_back_to_box_model_without_provider(self) -> None:
        channel = ChannelNetwork(default_scenario(), seed=0)

        state = channel.link_state(
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            "A2G",
        )

        self.assertTrue(state.los)


if __name__ == "__main__":
    unittest.main()
