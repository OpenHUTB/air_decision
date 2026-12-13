from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

from config import LinkParams, ScenarioConfig
from models import LinkState, Message


def _segment_intersects_box(
    p1: list[float],
    p2: list[float],
    box: tuple[float, float, float, float, float, float],
) -> bool:
    """判断 p1-p2 线段是否与轴对齐包围盒相交，使用等距采样。"""
    xmin, ymin, zmin, xmax, ymax, zmax = box
    steps = 64
    for i in range(steps + 1):
        u = i / steps
        x = p1[0] + (p2[0] - p1[0]) * u
        y = p1[1] + (p2[1] - p1[1]) * u
        z = p1[2] + (p2[2] - p1[2]) * u
        if xmin <= x <= xmax and ymin <= y <= ymax and zmin <= z <= zmax:
            return True
    return False


class ChannelNetwork:
    """把 A2A/A2G/G2G 抽象为带时延和丢包的逻辑信道。"""

    def __init__(
        self,
        scenario: ScenarioConfig,
        seed: int = 0,
        los_provider: Callable[[list[float], list[float]], bool] | None = None,
    ):
        self.scenario = scenario
        self.rng = random.Random(seed)
        self.pending: list[tuple[float, Message]] = []
        self.los_provider = los_provider

    def link_type(self, src_kind: str, dst_kind: str) -> str:
        if src_kind == "uav" and dst_kind == "uav":
            return "A2A"
        if (src_kind == "uav" and dst_kind == "ugv") or (src_kind == "ugv" and dst_kind == "uav"):
            return "A2G"
        return "G2G"

    def link_state(
        self,
        src_pos: list[float],
        dst_pos: list[float],
        link_type: str,
    ) -> LinkState:
        params: LinkParams = self.scenario.links[link_type]
        if self.los_provider is not None:
            los = self.los_provider(src_pos, dst_pos)
        else:
            los = True
            for box in self.scenario.obstacles:
                if _segment_intersects_box(src_pos, dst_pos, box):
                    los = False
                    break

        if los:
            delay = params.delay_ms[0]
            loss = params.loss_base
        else:
            delay = params.delay_ms[1]
            loss = params.loss_nlos

        distance = math.dist(src_pos, dst_pos)
        delay += min(distance / 1000.0 * 0.1, 5.0)
        return LinkState(link_type, los, delay, loss)

    def send(self, msg: Message, src_pos: list[float], dst_pos: list[float], src_kind: str, dst_kind: str) -> bool:
        link = self.link_type(src_kind, dst_kind)
        state = self.link_state(src_pos, dst_pos, link)
        if self.rng.random() < state.loss_prob:
            return False
        arrive_time = msg.time + state.delay_ms / 1000.0
        self.pending.append((arrive_time, msg))
        return True

    def collect(self, now: float, agent_id: str) -> list[Message]:
        ready = [m for t, m in self.pending if t <= now and m.dst == agent_id]
        self.pending = [(t, m) for t, m in self.pending if t > now or m.dst != agent_id]
        return ready
