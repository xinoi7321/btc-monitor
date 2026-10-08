"""Target definition for ML models.

Target harus memperhitungkan fee dan slippage: pergerakan harga kecil yang
tidak menutupi biaya transaksi TIDAK dianggap sebagai target positif.

Definisi target per horizon:
- Binary: apakah price mencapai TP1 sebelum SL dalam horizon, setelah fee+slippage
- Multi-class: NAIK (LONG profit), TURUN (SHORT profit), NETRAL (tidak ada yang profit)

Fee default: 2 bps (taker), slippage: 1 bps -> total round-trip ~6 bps
Threshold minimum: 2x round-trip cost = ~12 bps movement

Target yang didefinisikan jelas per horizon:
- 5m:  TP1=1.0% (20 bps net), SL=1.5% (30 bps), horizon=12 candles (1h)
- 15m: TP1=1.5% (30 bps net), SL=2.0% (40 bps), horizon=16 candles (4h)
- 1h:  TP1=2.0% (40 bps net), SL=2.5% (50 bps), horizon=12 candles (12h)
- 4h:  TP1=3.0% (60 bps net), SL=3.5% (70 bps), horizon=12 candles (48h)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..models import Candle

TargetType = Literal["binary_long", "binary_short", "three_class"]


@dataclass(frozen=True)
class TargetConfig:
    """Konfigurasi target. Di-freeze untuk reproduktibilitas."""
    # Fee dan slippage (bps)
    fee_bps: float = 2.0
    slippage_bps: float = 1.0

    # Target threshold per horizon (bps) - minimal profit setelah biaya
    # Disesuaikan per horizon: timeframe lebih pendek = threshold lebih ketat
    min_profit_bps_per_horizon: dict[str, float] = field(default_factory=lambda: {
        "5m": 20.0,   # ~20 bps net after cost
        "15m": 30.0,  # ~30 bps net
        "1h": 40.0,   # ~40 bps net
        "4h": 60.0,   # ~60 bps net
    })

    # Stop loss multiplier relatif terhadap TP1
    # SL = TP1 * sl_multiplier (misal SL 1.5x TP1)
    sl_multiplier: float = 1.5

    # Horizon dalam jumlah candle
    horizon_candles: dict[str, int] = field(default_factory=lambda: {
        "5m": 12,    # 1 hour
        "15m": 16,   # 4 hours
        "1h": 12,    # 12 hours
        "4h": 12,    # 48 hours
    })

    # Target type per horizon
    target_type: TargetType = "three_class"

    @property
    def round_trip_cost_bps(self) -> float:
        return 2 * (self.fee_bps + self.slippage_bps)

    def get_min_profit_bps(self, horizon: str) -> float:
        """Minimum profit threshold untuk horizon tertentu (bps)."""
        return self.min_profit_bps_per_horizon.get(horizon, 30.0)

    @property
    def min_profit_threshold_bps(self) -> float:
        """Default threshold untuk backward compat (menggunakan 15m sebagai default)."""
        return self.get_min_profit_bps("15m")

    def get_sl_bps(self, horizon: str) -> float:
        """Stop loss dalam bps untuk horizon tertentu."""
        return self.get_min_profit_bps(horizon) * self.sl_multiplier


DEFAULT_TARGET_CONFIG = TargetConfig()


def compute_targets(candles: list[Candle], horizon: str,
                    config: TargetConfig = DEFAULT_TARGET_CONFIG) -> tuple[np.ndarray, np.ndarray]:
    """Hitung target binary (LONG profit, SHORT profit) untuk setiap candle.

    Target terdefinisi jelas:
    - LONG: harga high mencapai entry + TP1 SEBELUM low mencapai entry - SL
    - SHORT: harga low mencapai entry - TP1 SEBELUM high mencapai entry + SL

    Args:
        candles: Semua candle historis (full history)
        horizon: "5m", "15m", "1h", "4h"
        config: TargetConfig

    Returns:
        (y_long, y_short) - binary arrays untuk setiap candle yang bisa dievaluasi
        Candle yang tidak bisa dievaluasi (di akhir data) dikecualikan.
    """
    if horizon not in config.horizon_candles:
        raise ValueError(f"Horizon tidak didukung: {horizon}")

    h_candles = config.horizon_candles[horizon]
    n = len(candles)

    # Hanya candle yang punya future window penuh bisa dievaluasi
    max_idx = n - h_candles
    if max_idx <= 0:
        return np.array([], dtype=np.int8), np.array([], dtype=np.int8)

    closes = np.array([c.close for c in candles], dtype=np.float64)
    highs = np.array([c.high for c in candles], dtype=np.float64)
    lows = np.array([c.low for c in candles], dtype=np.float64)

    # Threshold dalam decimal (bps -> decimal)
    tp_bps = config.get_min_profit_bps(horizon)
    sl_bps = config.get_sl_bps(horizon)
    tp_thresh = tp_bps / 10000.0
    sl_thresh = sl_bps / 10000.0

    y_long = np.zeros(max_idx, dtype=np.int8)
    y_short = np.zeros(max_idx, dtype=np.int8)

    for i in range(max_idx):
        entry = closes[i]
        # Future window: i+1 sampai i+h_candles (inclusive)
        future_highs = highs[i+1:i+1+h_candles]
        future_lows = lows[i+1:i+1+h_candles]

        # LONG: TP1 hit before SL
        long_tp_price = entry * (1 + tp_thresh)
        long_sl_price = entry * (1 - sl_thresh)
        long_tp_hit = np.where(future_highs >= long_tp_price)[0]
        long_sl_hit = np.where(future_lows <= long_sl_price)[0]
        long_first_tp = long_tp_hit[0] if len(long_tp_hit) > 0 else h_candles
        long_first_sl = long_sl_hit[0] if len(long_sl_hit) > 0 else h_candles

        # SHORT: TP1 hit before SL
        short_tp_price = entry * (1 - tp_thresh)
        short_sl_price = entry * (1 + sl_thresh)
        short_tp_hit = np.where(future_lows <= short_tp_price)[0]
        short_sl_hit = np.where(future_highs >= short_sl_price)[0]
        short_first_tp = short_tp_hit[0] if len(short_tp_hit) > 0 else h_candles
        short_first_sl = short_sl_hit[0] if len(short_sl_hit) > 0 else h_candles

        # LONG profit jika TP hit sebelum SL
        long_profit = long_first_tp < long_first_sl

        # SHORT profit jika TP hit sebelum SL
        short_profit = short_first_tp < short_first_sl

        # Mutually exclusive: jika keduanya profit, pilih yang TP lebih cepat
        if long_profit and short_profit:
            if long_first_tp <= short_first_tp:
                y_long[i] = 1
            else:
                y_short[i] = 1
        elif long_profit:
            y_long[i] = 1
        elif short_profit:
            y_short[i] = 1

    return y_long, y_short


def compute_three_class_targets(candles: list[Candle], horizon: str,
                                 config: TargetConfig = DEFAULT_TARGET_CONFIG) -> np.ndarray:
    """Hitung target 3-class: 0=NETRAL, 1=LONG, 2=SHORT.

    Aturan: hanya satu arah yang profit. Jika keduanya profit (jarang),
    pilih yang TP lebih cepat. Jika tidak ada yang profit -> NETRAL.
    """
    y_long, y_short = compute_targets(candles, horizon, config)

    y = np.zeros_like(y_long, dtype=np.int8)

    # Keduanya profit -> pilih yang TP lebih cepat (butuh info timing)
    # Untuk simplicity: jika keduanya 1, cek yang lebih cepat hit TP
    both_profit = (y_long == 1) & (y_short == 1)
    if np.any(both_profit):
        # Re-evaluate timing untuk yang both_profit
        h_candles = config.horizon_candles[horizon]
        tp_bps = config.get_min_profit_bps(horizon)
        tp_thresh = tp_bps / 10000.0
        closes = np.array([c.close for c in candles], dtype=np.float64)
        highs = np.array([c.high for c in candles], dtype=np.float64)
        lows = np.array([c.low for c in candles], dtype=np.float64)

        for i in np.where(both_profit)[0]:
            entry = closes[i]
            future_highs = highs[i+1:i+1+h_candles]
            future_lows = lows[i+1:i+1+h_candles]

            long_tp_price = entry * (1 + tp_thresh)
            short_tp_price = entry * (1 - tp_thresh)
            long_tp_hit = np.where(future_highs >= long_tp_price)[0]
            short_tp_hit = np.where(future_lows <= short_tp_price)[0]
            long_first_tp = long_tp_hit[0] if len(long_tp_hit) > 0 else h_candles
            short_first_tp = short_tp_hit[0] if len(short_tp_hit) > 0 else h_candles

            if long_first_tp <= short_first_tp:
                y[i] = 1  # LONG
            else:
                y[i] = 2  # SHORT

    # Hanya LONG profit
    only_long = (y_long == 1) & (y_short == 0)
    y[only_long] = 1

    # Hanya SHORT profit
    only_short = (y_long == 0) & (y_short == 1)
    y[only_short] = 2

    # NETRAL = 0 (default)
    return y


def get_target_definition(horizon: str, config: TargetConfig = DEFAULT_TARGET_CONFIG) -> str:
    """Definisi target untuk dokumentasi/probabilitas."""
    h = config.horizon_candles.get(horizon, 0)
    tp_bps = config.get_min_profit_bps(horizon)
    sl_bps = config.get_sl_bps(horizon)
    return (
        f"Target: price mencapai TP1 ({tp_bps:.1f} bps dari entry) "
        f"sebelum SL ({sl_bps:.1f} bps) dalam {h} candle ({horizon} horizon). "
        f"Threshold minimum profit: {tp_bps:.1f} bps (above round-trip cost). "
        f"Fee={config.fee_bps} bps, slippage={config.slippage_bps} bps, "
        f"round-trip={config.round_trip_cost_bps:.1f} bps. "
        f"SL/TP ratio={config.sl_multiplier:.1f}x."
    )