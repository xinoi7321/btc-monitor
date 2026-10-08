"""Perhitungan entry zone, TP1-TP4, stop loss, trend line, risk/reward.

Aturan yang dapat dijelaskan:
- Entry zone: rentang ±0.5 * horizon_volatility di sekitar ref_price.
- TP1-TP4: level berdasarkan volatility multiplier dari entry (1.0x, 1.5x, 2.0x, 3.0x horizon_vol).
- Stop loss: volatility * sl_multiplier dari entry (konsisten dengan target config: TP1 * 1.5).
- Trend line: SMA 20 candle terakhir; level invalidasi = crossover SMA.
- Risk/reward = (TP2 - entry) / (entry - SL) setelah biaya.
- Volatilitas dari model (EWMA/Parkinson/GK), BUKAN penentu arah, HANYA untuk rentang harga.
"""
from __future__ import annotations

from typing import Any

from .models import Candle
from .ml.volatility import estimate_volatility, DEFAULT_VOL_CONFIG
from .patterns.features import sma
from .ml.targets import DEFAULT_TARGET_CONFIG


def compute_levels(candles: list[Candle], side: str, horizon: str,
                   vol_model_type: str = "ewma") -> dict[str, Any]:
    """Hitung semua level untuk satu peluang. Tidak ada yang mengirim order.

    Args:
        candles: List candle berurutan (lama -> baru)
        side: "LONG" atau "SHORT"
        horizon: "5m", "15m", "1h", "4h"
        vol_model_type: model volatilitas ("ewma", "parkinson", "garman_klass", "historical")

    Returns:
        dict dengan entry_zone, tp1-4, stop_loss, trend_line, risk_reward, supporting, conflicting
    """
    last = candles[-1]
    ref = last.close
    target_config = DEFAULT_TARGET_CONFIG

    # Estimate volatility untuk horizon ini
    vol_est = estimate_volatility(candles, horizon, model_type=vol_model_type)
    horizon_vol = vol_est.get("horizon_vol", 0.02)  # default 2% jika gagal
    atr_proxy = vol_est.get("atr_proxy", 0.0)

    # Gunakan horizon_vol sebagai basis (dalam decimal, misal 0.02 = 2%)
    # Pastikan minimum volatilitas untuk hindari level terlalu dekat
    min_vol = target_config.get_min_profit_bps(horizon) / 10000.0
    vol_basis = max(horizon_vol, min_vol, atr_proxy if atr_proxy > 0 else 0.0)

    # Entry zone: ±0.5 * vol_basis di sekitar ref_price
    entry_low = ref * (1 - 0.5 * vol_basis)
    entry_high = ref * (1 + 0.5 * vol_basis)
    entry_zone = (round(entry_low, 8), round(entry_high, 8))

    # TP1-TP4: volatility multipliers dari entry
    # TP1 = 1.0x vol_basis (consistent dengan target TP1)
    # TP2 = 1.5x, TP3 = 2.0x, TP4 = 3.0x
    tp_multipliers = [1.0, 1.5, 2.0, 3.0]
    sl_multiplier = target_config.sl_multiplier  # 1.5x TP1

    if side == "LONG":
        tp1 = ref * (1 + tp_multipliers[0] * vol_basis)
        tp2 = ref * (1 + tp_multipliers[1] * vol_basis)
        tp3 = ref * (1 + tp_multipliers[2] * vol_basis)
        tp4 = ref * (1 + tp_multipliers[3] * vol_basis)
        stop = ref * (1 - sl_multiplier * tp_multipliers[0] * vol_basis)
    else:
        tp1 = ref * (1 - tp_multipliers[0] * vol_basis)
        tp2 = ref * (1 - tp_multipliers[1] * vol_basis)
        tp3 = ref * (1 - tp_multipliers[2] * vol_basis)
        tp4 = ref * (1 - tp_multipliers[3] * vol_basis)
        stop = ref * (1 + sl_multiplier * tp_multipliers[0] * vol_basis)

    # Trend line: SMA 20
    ma = sma(candles, 20)
    trend_line: dict[str, Any] | None = None
    trend_method = ""
    if ma > 0:
        trend_line = {
            "value": round(ma, 8),
            "period": 20,
            "type": "sma",
            "side": "uptrend" if ref > ma else "downtrend",
            "invalidation_level": round(ma, 8),
            "invalidation_rule": "sinyal invalid jika close candle berikutnya di bawah (LONG) atau di atas (SHORT) SMA20",
        }
        trend_method = "sma_20"

    # Risk/reward: TP2 vs SL (net of costs)
    if side == "LONG":
        reward = tp2 - ref
        risk = ref - stop
    else:
        reward = ref - tp2
        risk = stop - ref

    # Adjust untuk biaya transaksi (round-trip)
    cost_bps = target_config.round_trip_cost_bps
    cost_pct = cost_bps / 10000.0
    reward_net = reward - ref * cost_pct
    risk_net = risk + ref * cost_pct
    rr = round(reward_net / risk_net, 4) if risk_net > 0 else 0.0

    # Faktor pendukung dan penentang
    supporting: list[str] = []
    conflicting: list[str] = []
    body = abs(last.close - last.open)
    rng = last.high - last.low

    # Candle strength relative to volatility
    if rng > 0:
        body_vol_ratio = (body / ref) / vol_basis if vol_basis > 0 else 0
        if body_vol_ratio > 0.5:
            supporting.append(f"body candle kuat ({body_vol_ratio:.1f}x vol basis)")
        else:
            conflicting.append(f"body candle lemah ({body_vol_ratio:.1f}x vol basis)")

        range_vol_ratio = (rng / ref) / vol_basis if vol_basis > 0 else 0
        if range_vol_ratio > 1.0:
            supporting.append(f"range candle luas ({range_vol_ratio:.1f}x vol basis)")

    if trend_line:
        if (side == "LONG" and trend_line["side"] == "uptrend") or \
           (side == "SHORT" and trend_line["side"] == "downtrend"):
            supporting.append("arah sesuai tren SMA20")
        else:
            conflicting.append("arah berlawanan dengan tren SMA20")

    # Volatility regime info
    supporting.append(f"vol basis: {vol_basis:.4f} ({vol_model_type})")
    if atr_proxy > 0:
        supporting.append(f"ATR proxy: {atr_proxy:.4f}")

    return {
        "entry_zone": entry_zone,
        "entry_method": f"ref_price ± 0.5 * vol_basis ({vol_model_type})",
        "tp1": round(tp1, 8),
        "tp2": round(tp2, 8),
        "tp3": round(tp3, 8),
        "tp4": round(tp4, 8),
        "tp_method": f"vol_basis * [1.0, 1.5, 2.0, 3.0] ({vol_model_type})",
        "stop_loss": round(stop, 8),
        "stop_method": f"vol_basis * {sl_multiplier:.1f} (SL = TP1 * {sl_multiplier:.1f})",
        "trend_line": trend_line,
        "trend_method": trend_method,
        "risk_reward": rr,
        "supporting": supporting,
        "conflicting": conflicting,
        "vol_basis": vol_basis,
        "vol_model": vol_model_type,
    }


def compute_levels_atr_fallback(candles: list[Candle], side: str, atr_value: float,
                                 horizon: str) -> dict[str, Any]:
    """Fallback ke ATR-based levels (backward compatibility)."""
    last = candles[-1]
    ref = last.close
    a = max(atr_value, 1e-9)
    target_config = DEFAULT_TARGET_CONFIG

    # Entry zone: ±0.5 ATR
    entry_low = ref - 0.5 * a
    entry_high = ref + 0.5 * a
    entry_zone = (round(entry_low, 8), round(entry_high, 8))

    # TP1-TP4: ATR multiplier (1.0, 1.5, 2.0, 3.0) dari entry
    if side == "LONG":
        tp1 = ref + 1.0 * a
        tp2 = ref + 1.5 * a
        tp3 = ref + 2.0 * a
        tp4 = ref + 3.0 * a
        stop = ref - 1.5 * a
    else:
        tp1 = ref - 1.0 * a
        tp2 = ref - 1.5 * a
        tp3 = ref - 2.0 * a
        tp4 = ref - 3.0 * a
        stop = ref + 1.5 * a

    # Trend line: SMA 20
    ma = sma(candles, 20)
    trend_line: dict[str, Any] | None = None
    trend_method = ""
    if ma > 0:
        trend_line = {
            "value": round(ma, 8),
            "period": 20,
            "type": "sma",
            "side": "uptrend" if ref > ma else "downtrend",
            "invalidation_level": round(ma, 8),
            "invalidation_rule": "sinyal invalid jika close candle berikutnya di bawah (LONG) atau di atas (SHORT) SMA20",
        }
        trend_method = "sma_20"

    # Risk/reward
    if side == "LONG":
        reward = tp2 - ref
        risk = ref - stop
    else:
        reward = ref - tp2
        risk = stop - ref
    rr = round(reward / risk, 4) if risk > 0 else 0.0

    supporting: list[str] = []
    conflicting: list[str] = []
    body = abs(last.close - last.open)
    rng = last.high - last.low
    if body > 0.5 * a:
        supporting.append("body candle kuat (>0.5 ATR)")
    else:
        conflicting.append("body candle lemah (<0.5 ATR)")
    if rng > 0.8 * a:
        supporting.append("jangkauan candle luas (>0.8 ATR)")
    if trend_line:
        if (side == "LONG" and trend_line["side"] == "uptrend") or \
           (side == "SHORT" and trend_line["side"] == "downtrend"):
            supporting.append("arah sesuai tren SMA20")
        else:
            conflicting.append("arah berlawanan dengan tren SMA20")

    return {
        "entry_zone": entry_zone,
        "entry_method": "ref_price ± 0.5 ATR (fallback)",
        "tp1": round(tp1, 8),
        "tp2": round(tp2, 8),
        "tp3": round(tp3, 8),
        "tp4": round(tp4, 8),
        "tp_method": "ATR multiplier (1.0, 1.5, 2.0, 3.0) dari ref_price",
        "stop_loss": round(stop, 8),
        "stop_method": "ATR * 1.5 dari ref_price",
        "trend_line": trend_line,
        "trend_method": trend_method,
        "risk_reward": rr,
        "supporting": supporting,
        "conflicting": conflicting,
        "vol_basis": a / ref if ref > 0 else 0,
        "vol_model": "atr_fallback",
    }


__all__ = ["compute_levels", "compute_levels_atr_fallback"]