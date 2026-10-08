"""Validasi kualitas data & likuiditas per koin.

Semua pemeriksaan memakai data yang sudah ada di store atau diambil dari REST.
Satu koin gagal tidak boleh menghentikan pemindaian koin lain.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .models import Candle, INTERVAL_MS
from .patterns.matchers import contiguous


@dataclass
class DataQuality:
    symbol: str
    horizon: str
    candle_count: int = 0
    min_required: int = 0
    fresh: bool = False
    last_close_time: int | None = None
    staleness_sec: float | None = None
    gap: bool = False
    contiguous_window: int = 0
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "horizon": self.horizon,
            "candle_count": self.candle_count,
            "min_required": self.min_required,
            "fresh": self.fresh,
            "last_close_time": self.last_close_time,
            "staleness_sec": self.staleness_sec,
            "gap": self.gap,
            "contiguous_window": self.contiguous_window,
            "issues": list(self.issues),
        }


@dataclass
class LiquidityInfo:
    """Likuiditas terakhir dari candle terbaru."""
    symbol: str
    horizon: str
    volume: float = 0.0
    quote_volume_usd: float = 0.0
    avg_spread_bps: float = 0.0
    score: str = "unknown"  # good | moderate | thin | unknown

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "horizon": self.horizon,
            "volume": round(self.volume, 4),
            "quote_volume_usd": round(self.quote_volume_usd, 2),
            "avg_spread_bps": round(self.avg_spread_bps, 4),
            "score": self.score,
        }


def assess_quality(candles: list[Candle], symbol: str, horizon: str,
                   min_candles: int = 200, fresh_sec: int = 120) -> DataQuality:
    """Cek completeness, kontiguitas, dan freshness candle."""
    step = INTERVAL_MS[horizon]
    now = int(time.time() * 1000)
    dq = DataQuality(symbol=symbol, horizon=horizon, min_required=min_candles)

    if not candles:
        dq.issues.append("tidak ada candle")
        return dq

    dq.candle_count = len(candles)
    dq.last_close_time = candles[-1].close_time

    # Freshness: candle terakhir harus cukup baru
    staleness = now - candles[-1].close_time
    dq.staleness_sec = staleness / 1000.0
    dq.fresh = staleness <= fresh_sec * 1000
    if not dq.fresh:
        dq.issues.append(f"candle terakhir stale ({staleness/1000:.0f}s)")

    # Cukup candle?
    if len(candles) < min_candles:
        dq.issues.append(f"candle kurang ({len(candles)} < {min_candles})")

    # Kontiguitas: cari window terbesar di akhir yang kontigu
    window = candles[-min_candles:]
    if contiguous(window):
        dq.contiguous_window = len(window)
    else:
        # cari window kontigu terbesar di akhir
        n = 0
        for i in range(len(window) - 1, 0, -1):
            if window[i].open_time - window[i - 1].open_time != step:
                break
            n += 1
        dq.contiguous_window = n + 1 if n > 0 else 1
        dq.gap = True
        dq.issues.append(f"ada gap; {len(window) - dq.contiguous_window} candle terakhir tidak kontigu")

    return dq


def assess_liquidity(candles: list[Candle], symbol: str, horizon: str,
                      min_daily_vol_usd: float = 1_000_000.0) -> LiquidityInfo:
    """Estimasi likuiditas dari volume & spread candle terbaru."""
    step = INTERVAL_MS[horizon]
    li = LiquidityInfo(symbol=symbol, horizon=horizon)

    if not candles or candles[-1].close <= 0:
        li.score = "unknown"
        return li

    last = candles[-1]
    li.volume = last.volume
    li.quote_volume_usd = last.volume * last.close

    # Rata-rata spread (high - low) dalam bps
    window = candles[-20:] if len(candles) >= 20 else candles
    spreads = [(c.high - c.low) / c.close * 1e4 for c in window if c.close > 0]
    li.avg_spread_bps = sum(spreads) / len(spreads) if spreads else 0.0

    # Daily volume estimate (skala ke 1 hari)
    candles_per_day = 86_400_000 / step
    avg_vol = sum(c.volume * c.close for c in window) / len(window) if window else 0
    daily_vol_usd = avg_vol * candles_per_day

    if daily_vol_usd >= min_daily_vol_usd * 5:
        li.score = "good"
    elif daily_vol_usd >= min_daily_vol_usd:
        li.score = "moderate"
    elif daily_vol_usd > 0:
        li.score = "thin"
    else:
        li.score = "unknown"

    return li
