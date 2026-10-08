from __future__ import annotations

import logging

from ..models import Candle, Signal
from .features import atr, sma, volume_zscore
from .matchers import Matcher, contiguous, default_matchers

_F = "dropped_trend"
_V = "dropped_volume"
_FILTERED = {_F, _V}

log = logging.getLogger("patterns")


class PatternEngine:
    """Dievaluasi saat candle CLOSE (stabil, tanpa repaint).
    Aturan resolusi: sinyal berlawanan arah pada candle yang sama saling membatalkan."""

    def __init__(self, matchers: list[Matcher] | None = None, min_confidence: float = 0.6,
                 ttl_sec: int = 30, min_history: int = 40,
                 trend_filter: bool = True, trend_lookback: int = 20) -> None:
        self.matchers = matchers or default_matchers()
        self.min_confidence = min_confidence
        self.ttl_sec = ttl_sec
        self.min_history = min_history
        self.trend_filter = trend_filter
        self.trend_lookback = trend_lookback

    def __init__(self, matchers: list[Matcher] | None = None, min_confidence: float = 0.6,
                 ttl_sec: int = 30, min_history: int = 40,
                 trend_filter: bool = True, trend_lookback: int = 20,
                 volume_gate: bool = True, min_volume_zscore: float = 0.0) -> None:
        self.matchers = matchers or default_matchers()
        self.min_confidence = min_confidence
        self.ttl_sec = ttl_sec
        self.min_history = min_history
        self.trend_filter = trend_filter
        self.trend_lookback = trend_lookback
        self.volume_gate = volume_gate
        self.min_volume_zscore = min_volume_zscore

    def evaluate(self, candles: list[Candle]) -> list[Signal]:
        """Mengembalikan semua sinyal mentah (untumin dicatat). Pemilihan di `select`.
        Filter kondisional yang *bisa dimatikan*: trend SMA, volume z-score. Sinyal yang
        tidak lolah ditandai `dropped_*` agar statistik (berapa banyak terbuang) jelas,
        tapi tetap tercatat."""
        if len(candles) < self.min_history:
            return []
        window = candles[-self.min_history:]
        if not contiguous(window):
            log.warning("Ada gap pada %d candle terakhir (%s); evaluasi dilewati",
                        self.min_history, candles[-1].interval)
            return []
        a = atr(candles[-30:])
        trend = ""
        if self.trend_filter and a > 0:
            ma = sma(candles, self.trend_lookback)
            if ma:
                trend = "LONG" if candles[-1].close > ma else "SHORT"
        vol_z = volume_zscore(candles, 20) if self.volume_gate and a > 0 else None
        out: list[Signal] = []
        for m in self.matchers:
            s = m.match(candles, a)
            if s:
                s.ttl_sec = self.ttl_sec
                if trend and s.side != trend:
                    s.status = _F
                elif vol_z is not None and vol_z < self.min_volume_zscore:
                    s.status = _V
                out.append(s)
        return out

    def select(self, signals: list[Signal]) -> Signal | None:
        good = [s for s in signals
                if s.confidence >= self.min_confidence and s.status not in _FILTERED]
        if not good:
            return None
        if len({s.side for s in good}) > 1:
            for s in good:
                s.status = "dropped_conflict"
            return None
        best = max(good, key=lambda s: s.confidence)
        return best
