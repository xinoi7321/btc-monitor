from __future__ import annotations

import logging
import time

from .models import Candle, now_ms

log = logging.getLogger("state")


class AppState:
    """State bersama yang dibaca dashboard dan Order Manager."""

    def __init__(self) -> None:
        self.started_at = now_ms()
        self.kill_switch = False
        self.kill_reason = ""
        self.last_price: float | None = None
        self.last_trade_local: float | None = None  # time.monotonic()
        self.last_trade_event_ts: int | None = None
        self.last_latency_ms: int | None = None
        self.live: dict[str, Candle | None] = {}
        self.counters = {"signals": 0, "orders": 0, "rejected": 0}

    def touch_trade(self, price: float, event_ts: int) -> None:
        self.last_price = price
        self.last_trade_local = time.monotonic()
        self.last_trade_event_ts = event_ts
        self.last_latency_ms = now_ms() - event_ts

    def feed_age_sec(self) -> float | None:
        if self.last_trade_local is None:
            return None
        return time.monotonic() - self.last_trade_local

    def engage_kill(self, reason: str) -> None:
        if not self.kill_switch:
            log.error("KILL SWITCH aktif: %s", reason)
        self.kill_switch = True
        self.kill_reason = reason

    def release_kill(self) -> None:
        self.kill_switch = False
        self.kill_reason = ""
