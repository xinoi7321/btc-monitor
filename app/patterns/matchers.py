from __future__ import annotations

from typing import Protocol

from ..models import INTERVAL_MS, Candle, Signal
from .features import atr, body, correlation, is_bear, is_bull, volume_zscore


class Matcher(Protocol):
    name: str

    def match(self, candles: list[Candle], atr_value: float) -> Signal | None: ...


def _sig(name: str, side: str, conf: float, candles: list[Candle], a: float) -> Signal:
    last = candles[-1]
    return Signal(pattern=name, timeframe=last.interval, side=side,
                  confidence=round(max(0.0, min(conf, 0.95)), 2),
                  ref_price=last.close, candle_ts=last.open_time, atr=a)


class EngulfingMatcher:
    name = "engulfing"

    def match(self, candles: list[Candle], atr_value: float) -> Signal | None:
        if len(candles) < 2 or atr_value <= 0:
            return None
        p, c = candles[-2], candles[-1]
        if body(c) < 0.5 * atr_value:
            return None
        strength = 0.5 + 0.2 * min(body(c) / atr_value, 2.0)
        if is_bear(p) and is_bull(c) and c.close >= p.open and c.open <= p.close:
            return _sig("bullish_engulfing", "LONG", strength, candles, atr_value)
        if is_bull(p) and is_bear(c) and c.close <= p.open and c.open >= p.close:
            return _sig("bearish_engulfing", "SHORT", strength, candles, atr_value)
        return None


class PinBarMatcher:
    name = "pin_bar"

    def match(self, candles: list[Candle], atr_value: float) -> Signal | None:
        if len(candles) < 2 or atr_value <= 0:
            return None
        c = candles[-1]
        rng = c.high - c.low
        if rng < 0.8 * atr_value or rng == 0:
            return None
        lower = min(c.open, c.close) - c.low
        upper = c.high - max(c.open, c.close)
        b = body(c)
        conf = 0.55 + 0.15 * min(rng / atr_value, 2.0)
        if lower >= 2 * b and lower >= 0.6 * rng:
            return _sig("hammer", "LONG", conf, candles, atr_value)
        if upper >= 2 * b and upper >= 0.6 * rng:
            return _sig("shooting_star", "SHORT", conf, candles, atr_value)
        return None


class VolumeBreakoutMatcher:
    name = "volume_breakout"

    def __init__(self, lookback: int = 20, z_min: float = 2.0) -> None:
        self.lookback = lookback
        self.z_min = z_min

    def match(self, candles: list[Candle], atr_value: float) -> Signal | None:
        n = self.lookback
        if len(candles) < n + 2:
            return None
        prior = candles[-n - 1:-1]
        c = candles[-1]
        z = volume_zscore(candles, n)
        if z < self.z_min:
            return None
        conf = 0.55 + 0.1 * min(z - self.z_min + 1, 3.0)
        if c.close > max(x.high for x in prior):
            return _sig("breakout_up", "LONG", conf, candles, atr_value)
        if c.close < min(x.low for x in prior):
            return _sig("breakout_down", "SHORT", conf, candles, atr_value)
        return None


class ShapeMatcher:
    """Mencocokkan bentuk N close terakhir dengan template (korelasi pada data ternormalisasi)."""

    name = "shape"

    def __init__(self, n: int = 12, threshold: float = 0.9) -> None:
        self.n = n
        self.threshold = threshold
        v = [abs(i - (n - 1) / 2) for i in range(n)]  # bentuk V simetris
        self.templates = {
            "v_bottom": ("LONG", v),
            "inverted_v_top": ("SHORT", [-x for x in v]),
        }

    def match(self, candles: list[Candle], atr_value: float) -> Signal | None:
        if len(candles) < self.n:
            return None
        closes = [c.close for c in candles[-self.n:]]
        best: tuple[float, str, str] | None = None
        for name, (side, tpl) in self.templates.items():
            r = correlation(closes, tpl)
            if r >= self.threshold and (best is None or r > best[0]):
                best = (r, name, side)
        if best is None:
            return None
        r, name, side = best
        return _sig(name, side, 0.45 + 0.5 * r - 0.3, candles, atr_value)


def default_matchers() -> list[Matcher]:
    return [EngulfingMatcher(), PinBarMatcher(), VolumeBreakoutMatcher(), ShapeMatcher()]


def contiguous(candles: list[Candle]) -> bool:
    if len(candles) < 2:
        return True
    step = INTERVAL_MS[candles[-1].interval]
    return all(b.open_time - a.open_time == step for a, b in zip(candles[:-1], candles[1:]))


__all__ = ["Matcher", "default_matchers", "contiguous", "atr"]
