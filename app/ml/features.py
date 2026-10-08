"""Feature engineering for ML models.

Semua fitur dibangun HANYA dari data yang tersedia pada saat prediksi (tanpa look-ahead).
Fitur bersifat time-series: return, momentum, volatility, volume, price position.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..models import Candle
from .volatility import estimate_volatility, DEFAULT_VOL_CONFIG


@dataclass(frozen=True)
class FeatureConfig:
    """Konfigurasi fitur. Di-freeze untuk reproduktibilitas."""
    # Return periods (dalam jumlah candle)
    return_periods: tuple[int, ...] = (1, 2, 3, 5, 8, 13, 21)
    # Momentum: SMA crossovers
    momentum_sma_pairs: tuple[tuple[int, int], ...] = ((8, 21), (13, 34), (21, 55))
    # Volatility windows
    volatility_windows: tuple[int, ...] = (5, 13, 21, 34)
    # Volume windows
    volume_windows: tuple[int, ...] = (5, 13, 21)
    # Price position windows (distance from high/low)
    position_windows: tuple[int, ...] = (13, 21, 34)
    # RSI periods
    rsi_periods: tuple[int, ...] = (7, 14, 21)
    # ATR periods
    atr_periods: tuple[int, ...] = (7, 14, 21)
    # Volatility regime (untuk context, bukan direction)
    vol_regime_windows: tuple[int, ...] = (50, 100, 200)
    # Microstructure features (optional, set to None if not available)
    include_orderbook: bool = False
    include_funding: bool = False
    include_open_interest: bool = False
    include_taker_buy_sell_ratio: bool = False


DEFAULT_FEATURE_CONFIG = FeatureConfig()


def _log_return(close_now: float, close_prev: float) -> float:
    if close_prev <= 0 or close_now <= 0:
        return 0.0
    return math.log(close_now / close_prev)


def _sma(values: Sequence[float], window: int) -> float | None:
    if len(values) < window:
        return None
    return sum(values[-window:]) / window


def _std(values: Sequence[float], window: int) -> float | None:
    if len(values) < window:
        return None
    mean = sum(values[-window:]) / window
    var = sum((v - mean) ** 2 for v in values[-window:]) / window
    return math.sqrt(max(var, 0.0))


def _rsi(closes: Sequence[float], period: int) -> float | None:
    if len(closes) < period + 1:
        return None
    gains = []
    losses = []
    for i in range(-period, 0):
        diff = closes[i] - closes[i - 1]
        if diff >= 0:
            gains.append(diff)
            losses.append(0.0)
        else:
            gains.append(0.0)
            losses.append(-diff)
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Clamp to [0, 100] for numerical stability
    return max(0.0, min(100.0, rsi))


def _atr(candles: Sequence[Candle], period: int) -> float | None:
    if len(candles) < period + 1:
        return None
    trs = []
    for i in range(-period, 0):
        c = candles[i]
        pc = candles[i - 1]
        tr = max(c.high - c.low, abs(c.high - pc.close), abs(c.low - pc.close))
        trs.append(tr)
    return sum(trs) / period


def _normalize(x: float, mean: float, std: float) -> float:
    if std == 0:
        return 0.0
    return (x - mean) / std


def build_features(candles: Sequence[Candle], config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> np.ndarray:
    """Bangun feature vector dari candle history.

    Args:
        candles: List candle berurutan (lama -> baru), minimal ~100 candle
        config: FeatureConfig untuk parameter

    Returns:
        1D numpy array of features (float32)
    """
    if len(candles) < max(
        max(config.return_periods),
        max(max(p) for p in config.momentum_sma_pairs),
        max(config.volatility_windows),
        max(config.volume_windows),
        max(config.position_windows),
        max(config.rsi_periods),
        max(config.atr_periods),
        max(config.vol_regime_windows),
    ) + 10:
        raise ValueError(f"Candle tidak cukup untuk feature engineering (butuh >{100})")

    closes = np.array([c.close for c in candles], dtype=np.float64)
    highs = np.array([c.high for c in candles], dtype=np.float64)
    lows = np.array([c.low for c in candles], dtype=np.float64)
    volumes = np.array([c.volume for c in candles], dtype=np.float64)

    features = []

    # 1. Log returns pada berbagai periode
    for p in config.return_periods:
        ret = _log_return(closes[-1], closes[-1 - p])
        features.append(ret)

    # 2. Momentum: SMA crossovers (fast - slow) / slow
    for fast, slow in config.momentum_sma_pairs:
        sma_fast = _sma(closes, fast)
        sma_slow = _sma(closes, slow)
        if sma_fast is not None and sma_slow is not None and sma_slow != 0:
            features.append((sma_fast - sma_slow) / sma_slow)
        else:
            features.append(0.0)

    # 3. Volatility: rolling std of log returns
    log_rets = np.diff(np.log(closes))
    for w in config.volatility_windows:
        vol = _std(log_rets, w)
        features.append(vol if vol is not None else 0.0)

    # 4. Volume: relative volume (current / rolling avg)
    for w in config.volume_windows:
        vol_avg = _sma(volumes, w)
        if vol_avg is not None and vol_avg > 0:
            features.append(volumes[-1] / vol_avg)
        else:
            features.append(1.0)

    # 5. Price position: (close - low) / (high - low) over window
    for w in config.position_windows:
        window_high = max(highs[-w:])
        window_low = min(lows[-w:])
        if window_high > window_low:
            pos = (closes[-1] - window_low) / (window_high - window_low)
        else:
            pos = 0.5
        features.append(pos)

    # 6. RSI
    for p in config.rsi_periods:
        rsi = _rsi(closes, p)
        features.append(rsi / 100.0 if rsi is not None else 0.5)

    # 7. ATR normalized by close
    for p in config.atr_periods:
        atr_val = _atr(candles, p)
        if atr_val is not None and closes[-1] > 0:
            features.append(atr_val / closes[-1])
        else:
            features.append(0.0)

    # 8. Volatility regime features (context only, not direction)
    # Bandingkan vol terbaru vs vol historis untuk deteksi regime
    for w in config.vol_regime_windows:
        if len(log_rets) >= w:
            recent_vol = _std(log_rets[-min(20, w//5):], min(20, w//5)) or 0.0
            hist_vol = _std(log_rets[-w:], w) or 1e-6
            features.append(recent_vol / hist_vol)  # ratio > 1 = vol expansion
        else:
            features.append(1.0)

    # 9. Candle shape features (last candle)
    last = candles[-1]
    body = abs(last.close - last.open)
    rng = last.high - last.low
    if rng > 0:
        features.append(body / rng)  # body ratio
        features.append((last.close - last.open) / rng)  # signed body
    else:
        features.append(0.0)
        features.append(0.0)

    # Upper/lower shadow ratios
    upper_shadow = last.high - max(last.open, last.close)
    lower_shadow = min(last.open, last.close) - last.low
    if rng > 0:
        features.append(upper_shadow / rng)
        features.append(lower_shadow / rng)
    else:
        features.append(0.0)
        features.append(0.0)

    # 10. Microstructure features (optional - return 0.0 if not available)
    # Order book imbalance (bid_volume - ask_volume) / (bid_volume + ask_volume)
    # Placeholder: requires order book depth data
    if config.include_orderbook:
        features.append(0.0)  # ob_imbalance
        features.append(0.0)  # bid_ask_spread_bps
    else:
        features.append(0.0)
        features.append(0.0)

    # Funding rate (untuk futures/perp)
    # Placeholder: requires funding rate data from exchange
    if config.include_funding:
        features.append(0.0)  # funding_rate
        features.append(0.0)  # funding_rate_ma (moving average)
    else:
        features.append(0.0)
        features.append(0.0)

    # Open interest change
    # Placeholder: requires open interest data
    if config.include_open_interest:
        features.append(0.0)  # oi_change_pct
    else:
        features.append(0.0)

    # Taker buy/sell ratio
    # Placeholder: requires trade side data
    if config.include_taker_buy_sell_ratio:
        features.append(0.0)  # taker_buy_ratio
    else:
        features.append(0.0)

    return np.array(features, dtype=np.float32)


def get_feature_names(config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> list[str]:
    """Nama fitur dalam urutan yang sama dengan build_features."""
    names = []
    for p in config.return_periods:
        names.append(f"ret_{p}")
    for fast, slow in config.momentum_sma_pairs:
        names.append(f"mom_sma_{fast}_{slow}")
    for w in config.volatility_windows:
        names.append(f"vol_{w}")
    for w in config.volume_windows:
        names.append(f"vol_rel_{w}")
    for w in config.position_windows:
        names.append(f"pos_{w}")
    for p in config.rsi_periods:
        names.append(f"rsi_{p}")
    for p in config.atr_periods:
        names.append(f"atr_norm_{p}")
    for w in config.vol_regime_windows:
        names.append(f"vol_regime_{w}")
    names.extend(["body_ratio", "signed_body", "upper_shadow", "lower_shadow"])
    
    # Microstructure features
    names.extend(["ob_imbalance", "bid_ask_spread_bps"])
    names.extend(["funding_rate", "funding_rate_ma"])
    names.append("oi_change_pct")
    names.append("taker_buy_ratio")
    
    return names


def build_feature_matrix(candles_list: Sequence[Sequence[Candle]],
                         config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> np.ndarray:
    """Bangun matrix fitur untuk multiple samples (untuk training).

    Args:
        candles_list: List of candle sequences, each ending at prediction time
        config: FeatureConfig

    Returns:
        2D numpy array (n_samples, n_features)
    """
    return np.vstack([build_features(c, config) for c in candles_list])