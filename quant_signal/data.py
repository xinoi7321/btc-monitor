"""Langkah 2 (data): ambil klines Binance, baca CSV, dan generator data sintetis untuk uji pipeline."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

BINANCE_URL = "https://api.binance.com/api/v3/klines"
KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]
INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}


def fetch_klines(symbol: str, interval: str, days: int, cache: str | None = None) -> pd.DataFrame:
    """Unduh klines historis dengan paginasi (1000 candle/permintaan)."""
    import requests

    if cache and Path(cache).exists():
        return load_csv(cache)

    step = INTERVAL_MS[interval]
    end = int(time.time() * 1000)
    start = end - days * 86_400_000
    rows = []
    while start < end:
        r = requests.get(
            BINANCE_URL,
            params={"symbol": symbol, "interval": interval, "startTime": start, "limit": 1000},
            timeout=15,
        )
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        start = batch[-1][0] + step
        time.sleep(0.15)   # sopan terhadap rate limit

    df = pd.DataFrame(rows, columns=KLINE_COLS)
    df = _clean(df)
    if cache:
        df.to_csv(cache)
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume", "taker_buy_base"):
        df[c] = df[c].astype(float)
    df = df.drop_duplicates("open_time").set_index("open_time").sort_index()
    # buang candle terakhir bila belum close
    return df[["open", "high", "low", "close", "volume", "taker_buy_base"]].iloc[:-1]


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    need = {"open", "high", "low", "close", "volume"}
    if not need.issubset(df.columns):
        raise ValueError(f"CSV harus punya kolom {sorted(need)}")
    return df.sort_index()


def check_integrity(df: pd.DataFrame, interval: str) -> list[str]:
    """Deteksi gap data; gap diam-diam merusak label dan fitur."""
    issues = []
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    gaps = df.index.to_series().diff().dropna()
    bad = gaps[gaps > step]
    if len(bad):
        issues.append(f"{len(bad)} gap data (terbesar {bad.max()})")
    if (df["high"] < df["low"]).any():
        issues.append("ada candle dengan high < low")
    return issues


def synthetic_ohlcv(
    n: int = 20_000,
    seed: int = 1,
    edge: float = 0.0,
    interval: str = "15m",
) -> pd.DataFrame:
    """Data sintetis dengan volatility clustering.

    edge = 0   -> random walk murni (TIDAK ADA edge; sistem yang jujur harus menolak memberi sinyal).
    edge > 0   -> sesekali ada 'burst' tren yang bisa dideteksi dari lonjakan volume + arah candle
                  pertama. Dipakai untuk memastikan pipeline MAMPU menemukan edge bila memang ada.
    """
    rng = np.random.default_rng(seed)
    sigma = np.empty(n)
    sigma[0] = 0.002
    for t in range(1, n):
        sigma[t] = np.sqrt(1e-7 + 0.1 * (sigma[t - 1] * rng.standard_normal()) ** 2 + 0.85 * sigma[t - 1] ** 2)
    sigma = np.clip(sigma, 5e-4, 6e-3)

    ret = sigma * rng.standard_normal(n)
    volume = rng.lognormal(mean=3.0, sigma=0.4, size=n)

    if edge > 0:
        t = 60
        while t < n - 12:
            if rng.random() < 0.03:
                s = rng.choice([-1, 1])
                volume[t] *= 3.5
                ret[t] = s * abs(ret[t]) + s * 0.5 * sigma[t]
                ret[t + 1 : t + 9] += s * edge * sigma[t + 1 : t + 9]
                t += 12
            else:
                t += 1

    close = 100.0 * np.exp(np.cumsum(ret))
    open_ = np.concatenate([[100.0], close[:-1]])
    noise_up = np.abs(rng.standard_normal(n)) * sigma * 0.5
    noise_dn = np.abs(rng.standard_normal(n)) * sigma * 0.5
    high = np.maximum(open_, close) * (1 + noise_up)
    low = np.minimum(open_, close) * (1 - noise_dn)

    idx = pd.date_range("2024-01-01", periods=n, freq=interval.replace("m", "min"), tz="UTC")
    taker = volume * np.clip(0.5 + 0.8 * np.tanh(ret / sigma) * 0.2 + rng.normal(0, 0.05, n), 0.05, 0.95)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume, "taker_buy_base": taker},
        index=idx,
    )
