from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

INTERVAL_MS: dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}


_clock_override: Callable[[], int] | None = None


def now_ms() -> int:
    """Waktu sekarang (ms). Default jam dinding; backtest menggantinya lewat `simulated_clock`."""
    clock = _clock_override
    return clock() if clock is not None else int(time.time() * 1000)


@contextmanager
def simulated_clock(clock: Callable[[], int]) -> Iterator[None]:
    """HANYA untuk backtest: semua pemanggil now_ms() memakai `clock` selama blok ini,
    sehingga cooldown, TTL sinyal, dan pergantian hari mengikuti waktu candle, bukan waktu dinding."""
    global _clock_override
    prev = _clock_override
    _clock_override = clock
    try:
        yield
    finally:
        _clock_override = prev


@dataclass(slots=True)
class Candle:
    symbol: str
    interval: str
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int
    trades: int = 0
    source: str = "rest"  # rest | ws

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class Trade:
    trade_id: int
    price: float
    qty: float
    ts: int  # ms, waktu trade di exchange
    is_buyer_maker: bool = False


@dataclass(slots=True)
class Signal:
    pattern: str
    timeframe: str
    side: str  # LONG | SHORT
    confidence: float
    ref_price: float
    candle_ts: int
    atr: float
    ttl_sec: int = 30
    signal_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: int = field(default_factory=now_ms)
    status: str = "new"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class OrderIntent:
    client_order_id: str
    symbol: str
    side: str  # BUY | SELL
    qty: float
    ref_price: float
    stop_price: float
    take_profit: float
    signal_id: str
    created_at: int = field(default_factory=now_ms)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class OrderResult:
    client_order_id: str
    status: str  # FILLED | REJECTED
    filled_qty: float = 0.0
    avg_price: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class Position:
    symbol: str
    side: str  # LONG | SHORT
    qty: float
    entry: float
    stop: float
    take_profit: float
    opened_at: int = field(default_factory=now_ms)

    def to_dict(self) -> dict:
        return asdict(self)
