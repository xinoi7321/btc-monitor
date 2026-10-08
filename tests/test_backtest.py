"""Uji Backtester secara offline dengan candle sintetis (hasil baru backtest engine)."""
import asyncio

from app.backtest import Backtester
from app.config import Settings
from tests.helpers import make_candles


def _run(coro):
    return asyncio.run(coro)


def _flat(n=38, base=100.0):
    return [base + (0.5 if i % 2 else -0.5) for i in range(n)]


def test_backtest_fills_on_bullish_engulfing():
    step = 60_000
    base = 1_700_000_040_000
    # 38 candle fluktuasi kecil, lalu jepret 97 dan terusik 104 -> bullish engulfing
    closes = _flat(38) + [97.0, 104.0]
    hist = make_candles(closes, start=base, spread=0.5)

    s = Settings(intervals=("1m",), db_path=":memory:", cooldown_sec=0,
                 backfill_candles=100, min_confidence=0.5, min_qty=0.001, qty_step=0.001,
                 feed_stale_sec=10**9, paper_slippage_bps=1.0, paper_fee_bps=2.0)
    bt = Backtester(s)
    rep = _run(bt.run(hist))
    assert rep.n_signals_selected >= 1
    assert rep.n_filled >= 1
    orders = bt.store.list_orders()
    assert any(o["side"] == "BUY" and o["status"] == "FILLED" for o in orders)
    assert any(o["pattern"] == "bullish_engulfing" for o in bt.store.list_signals())


def test_backtest_take_profit_closes_position():
    step = 60_000
    base = 1_700_000_040_000
    # candle ke-40 bullish engulfing masuk LONG, lalu naik tinggi -> TP kena
    closes = _flat(38) + [97.0, 104.0] + [130.0, 130.0, 130.0]
    hist = make_candles(closes, start=base, spread=0.5)
    s = Settings(intervals=("1m",), db_path=":memory:", cooldown_sec=0,
                 backfill_candles=100, min_confidence=0.5, min_qty=0.001, qty_step=0.001,
                 feed_stale_sec=10**9, paper_slippage_bps=1.0, paper_fee_bps=2.0,
                 risk_per_trade_pct=1.0, atr_stop_mult=1.5, rr_ratio=2.0)
    bt = Backtester(s)
    rep = _run(bt.run(hist))
    assert rep.n_filled >= 1
    assert rep.n_tp >= 1     # posisi harus tertutup oleh take-profit
    assert rep.realized_pnl > 0
