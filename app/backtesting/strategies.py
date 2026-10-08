"""Baseline pembanding. Parameter ditetapkan DI MUKA (bukan hasil tuning pada data apa pun)."""
from __future__ import annotations

from ..models import Candle, Signal
from ..patterns.matchers import contiguous
from .venue import TradeRecord


class SmaCrossMatcher:
    """Momentum sederhana: close menyilang naik di atas SMA(n) -> LONG; menyilang turun -> SHORT.
    Memakai antarmuka Matcher yang sama dengan pola agar melewati OrderManager yang sama."""

    name = "sma_cross"

    def __init__(self, n: int = 50, confidence: float = 0.7) -> None:
        self.n = n
        self.confidence = confidence

    def match(self, candles: list[Candle], atr_value: float) -> Signal | None:
        n = self.n
        if len(candles) < n + 1 or atr_value <= 0 or not contiguous(candles[-(n + 1):]):
            return None
        sma_now = sum(c.close for c in candles[-n:]) / n
        sma_prev = sum(c.close for c in candles[-n - 1:-1]) / n
        prev, cur = candles[-2].close, candles[-1].close
        if prev <= sma_prev and cur > sma_now:
            side = "LONG"
        elif prev >= sma_prev and cur < sma_now:
            side = "SHORT"
        else:
            return None
        last = candles[-1]
        return Signal(pattern=f"sma{n}_cross", timeframe=last.interval, side=side,
                      confidence=self.confidence, ref_price=last.close,
                      candle_ts=last.open_time, atr=atr_value)


def buy_and_hold(candles: list[Candle], initial_equity: float, slippage_bps: float, fee_bps: float,
                 notional_cap: float | None = None) -> tuple[list[TradeRecord], list[tuple[int, float]], float]:
    """Beli di open candle pertama, jual di close candle terakhir; biaya sama dengan strategi lain.
    Tanpa leverage. notional_cap membatasi modal yang dipakai (mis. = MAX_NOTIONAL_USD strategi).
    Mengembalikan (trades, kurva_ekuitas_mtm, eksposur_rata_rata)."""
    slip, fee = slippage_bps / 1e4, fee_bps / 1e4
    first, last = candles[0], candles[-1]
    fill = first.open * (1 + slip)
    budget = initial_equity if notional_cap is None else min(initial_equity, notional_cap)
    qty = budget / (fill * (1 + fee))
    entry_fee = fill * qty * fee
    cash = initial_equity - qty * fill - entry_fee
    curve = [(c.close_time, cash + qty * c.close) for c in candles]
    exit_px = last.close * (1 - slip)
    exit_fee = exit_px * qty * fee
    gross = (exit_px - fill) * qty
    slip_cost = (fill - first.open) * qty + (last.close - exit_px) * qty
    tr = TradeRecord("LONG", qty, first.open_time, last.close_time, first.open, fill, last.close,
                     exit_px, "end_of_data", gross, entry_fee + exit_fee, slip_cost,
                     gross - entry_fee - exit_fee, fill * qty)
    return [tr], curve, (fill * qty) / initial_equity
