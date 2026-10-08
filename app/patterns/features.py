from __future__ import annotations

import math

from ..models import Candle


def atr(candles: list[Candle], n: int = 14) -> float:
    """Average True Range (SMA dari TR) pada n candle terakhir."""
    if len(candles) < 2:
        return 0.0
    trs = []
    for prev, cur in zip(candles[:-1], candles[1:]):
        trs.append(max(cur.high - cur.low, abs(cur.high - prev.close), abs(cur.low - prev.close)))
    window = trs[-n:]
    return sum(window) / len(window)


def volume_zscore(candles: list[Candle], n: int = 20) -> float:
    """Z-score volume candle terakhir terhadap n candle sebelumnya."""
    if len(candles) < n + 1:
        return 0.0
    base = [c.volume for c in candles[-n - 1:-1]]
    mean = sum(base) / n
    var = sum((v - mean) ** 2 for v in base) / n
    sd = math.sqrt(var)
    return 0.0 if sd == 0 else (candles[-1].volume - mean) / sd


def body(c: Candle) -> float:
    return abs(c.close - c.open)


def sma(candles: list[Candle], n: int = 20) -> float:
    """Rata-rata sederata n candle terakhir (penutupan)."""
    if len(candles) < n:
        return 0.0
    return sum(c.close for c in candles[-n:]) / n


def is_bull(c: Candle) -> bool:
    return c.close > c.open


def is_bear(c: Candle) -> bool:
    return c.close < c.open


def zscore_norm(xs: list[float]) -> list[float]:
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))
    return [0.0] * len(xs) if sd == 0 else [(x - m) / sd for x in xs]


def correlation(a: list[float], b: list[float]) -> float:
    """Pearson correlation = cosine similarity pada data yang sudah dinormalisasi."""
    na, nb = zscore_norm(a), zscore_norm(b)
    return sum(x * y for x, y in zip(na, nb)) / len(a)
