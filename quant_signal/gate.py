"""Langkah 7-8: gerbang sinyal dan format output.

Sinyal hanya keluar jika:
  1. probabilitas TERKALIBRASI >= threshold (default 0.75), dan
  2. expected value (setelah biaya) > 0.

Catatan: timeout diperlakukan sebagai kalah (label 0) dengan kerugian sebesar SL.
Ini konservatif; di data nyata rugi timeout biasanya lebih kecil dari SL.
"""
from __future__ import annotations

from dataclasses import dataclass

DEFAULT_THRESHOLD = 0.75


def expected_value(p: float, tp_frac: float, sl_frac: float, cost_frac: float) -> float:
    """EV per trade sebagai fraksi harga, setelah biaya round-trip."""
    return p * (tp_frac - cost_frac) - (1 - p) * (sl_frac + cost_frac)


def breakeven_winrate(tp_frac: float, sl_frac: float, cost_frac: float) -> float:
    """Win rate minimum agar EV = 0 dengan TP/SL/biaya yang diberikan."""
    return (sl_frac + cost_frac) / (tp_frac + sl_frac)


def should_emit(
    p: float,
    tp_frac: float,
    sl_frac: float,
    cost_frac: float,
    threshold: float = DEFAULT_THRESHOLD,
) -> bool:
    if p != p or p < threshold:   # NaN atau di bawah ambang
        return False
    return expected_value(p, tp_frac, sl_frac, cost_frac) > 0


@dataclass(frozen=True)
class Signal:
    symbol: str
    side: str            # "LONG" / "SHORT"
    probability: float   # terkalibrasi
    entry: float
    tp: float
    sl: float
    horizon_candles: int
    interval: str
    ev_frac: float
    bucket_hit_rate: float | None = None
    bucket_n: int | None = None

    def format(self) -> str:
        sgn = 1 if self.side == "LONG" else -1
        tp_pct = sgn * (self.tp - self.entry) / self.entry * 100
        sl_pct = sgn * (self.sl - self.entry) / self.entry * 100
        lines = [
            f"{self.symbol}  {self.side}   probabilitas {self.probability * 100:.0f}% (terkalibrasi)",
            f"Entry  : {self.entry:,.2f}",
            f"TP     : {self.tp:,.2f}   ({tp_pct:+.2f}%)",
            f"SL     : {self.sl:,.2f}   ({sl_pct:+.2f}%)",
            f"Horizon: maks {self.horizon_candles} candle {self.interval}",
            f"EV     : {self.ev_frac * 100:+.3f}% per trade setelah biaya",
        ]
        if self.bucket_hit_rate is not None and self.bucket_n:
            lines.append(
                f"Dasar  : bucket serupa di OOS hit rate {self.bucket_hit_rate * 100:.0f}% (n={self.bucket_n})"
            )
        return "\n".join(lines)


def build_signal(
    symbol: str,
    interval: str,
    side: str,
    p: float,
    entry: float,
    atr_value: float,
    k_tp: float,
    k_sl: float,
    horizon: int,
    cost_frac: float,
    threshold: float = DEFAULT_THRESHOLD,
    bucket_hit_rate: float | None = None,
    bucket_n: int | None = None,
) -> Signal | None:
    """Bangun sinyal live dari prediksi terkalibrasi. Kembalikan None jika tidak lolos gerbang."""
    sgn = 1 if side.upper() == "LONG" else -1
    tp = entry + sgn * k_tp * atr_value
    sl = entry - sgn * k_sl * atr_value
    tp_frac = k_tp * atr_value / entry
    sl_frac = k_sl * atr_value / entry
    if not should_emit(p, tp_frac, sl_frac, cost_frac, threshold):
        return None
    return Signal(
        symbol=symbol,
        side=side.upper(),
        probability=p,
        entry=entry,
        tp=tp,
        sl=sl,
        horizon_candles=horizon,
        interval=interval,
        ev_frac=expected_value(p, tp_frac, sl_frac, cost_frac),
        bucket_hit_rate=bucket_hit_rate,
        bucket_n=bucket_n,
    )
