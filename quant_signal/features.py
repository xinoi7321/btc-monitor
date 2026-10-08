"""Langkah 2: fitur.

ATURAN BESI: fitur di baris t hanya boleh memakai data sampai candle t (sudah close).
Fungsi yang sama dipakai untuk backtest dan live supaya tidak ada selisih diam-diam.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from labeling import atr


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_features(df: pd.DataFrame, atr_period: int = 14) -> pd.DataFrame:
    o, h, l, c, v = (df[x] for x in ("open", "high", "low", "close", "volume"))
    logc = np.log(c)
    lr = logc.diff()
    a = atr(df, atr_period)

    f = pd.DataFrame(index=df.index)
    for k in (1, 3, 6, 12, 24, 48):
        f[f"ret_{k}"] = logc.diff(k)

    f["atr_pct"] = a / c
    f["vol_ratio"] = lr.rolling(6).std() / lr.rolling(48).std()

    for w in (20, 50):
        sma = c.rolling(w).mean()
        sd = c.rolling(w).std()
        f[f"z_{w}"] = (c - sma) / sd
    f["dist_sma50_atr"] = (c - c.rolling(50).mean()) / a
    f["rsi14"] = rsi(c, 14)

    f["vol_rel"] = v / v.rolling(20).mean()

    rng = (h - l).replace(0, np.nan)
    f["body"] = (c - o) / rng
    f["upper_wick"] = (h - np.maximum(o, c)) / rng
    f["lower_wick"] = (np.minimum(o, c) - l) / rng
    f["body_atr"] = (c - o) / a

    if "taker_buy_base" in df.columns:
        ratio = df["taker_buy_base"] / v.replace(0, np.nan)
        f["taker_ratio"] = ratio
        f["taker_ratio_ma6"] = ratio.rolling(6).mean()

    if isinstance(df.index, pd.DatetimeIndex):
        hour = df.index.hour + df.index.minute / 60
        f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        f["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    return f.replace([np.inf, -np.inf], np.nan)
