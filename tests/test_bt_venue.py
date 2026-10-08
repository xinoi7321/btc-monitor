"""Biaya, slippage, SL/TP dalam satu candle, gap, dan gating posisi pada BacktestVenue."""
import asyncio

import pytest

from app.backtesting.venue import BacktestVenue
from app.models import OrderIntent
from tests.bt_helpers import mk


def run(c):
    return asyncio.run(c)


def intent(side="BUY", qty=2.0, stop=90.0, tp=110.0):
    return OrderIntent("id1", "BTC", side, qty, 100.0, stop, tp, "sig")


def open_long(v, **kw):
    v.last_price = 100.0
    assert run(v.place_order(intent(**kw))).status == "FILLED"
    v.begin_candle(mk(0, 100.0, 100.0, 100.0, 100.0))


def test_costs_exact_on_take_profit():
    v = BacktestVenue(slippage_bps=10, fee_bps=5)
    open_long(v)
    v.on_candle(mk(60_000, 100.0, 111.0, 100.0, 110.0))  # TP kena
    t = v.trades[0]
    assert t.reason == "take_profit"
    assert t.entry_price == pytest.approx(100.1)
    assert t.exit_price == pytest.approx(110 * 0.999)
    gross = (110 * 0.999 - 100.1) * 2
    fees = (100.1 * 2 + 110 * 0.999 * 2) * 0.0005
    assert t.gross_pnl == pytest.approx(gross) and t.fees == pytest.approx(fees)
    assert t.net_pnl == pytest.approx(gross - fees)
    assert t.slippage == pytest.approx(0.1 * 2 + 0.11 * 2)
    assert v.fees_total == pytest.approx(fees) and v.slippage_total == pytest.approx(0.42)


def test_stop_and_tp_same_candle_assumes_stop_long():
    v = BacktestVenue(0, 0)
    open_long(v)
    v.on_candle(mk(60_000, 100.0, 120.0, 80.0, 100.0))  # menyentuh SL (90) dan TP (110)
    assert v.trades[0].reason == "stop_loss" and v.trades[0].net_pnl < 0


def test_stop_and_tp_same_candle_assumes_stop_short():
    v = BacktestVenue(0, 0)
    v.last_price = 100.0
    run(v.place_order(intent(side="SELL", stop=110.0, tp=90.0)))
    v.begin_candle(mk(0, 100.0, 100.0, 100.0, 100.0))
    v.on_candle(mk(60_000, 100.0, 120.0, 80.0, 100.0))
    assert v.trades[0].reason == "stop_loss" and v.trades[0].net_pnl < 0


def test_gap_through_stop_exits_at_open_not_stop():
    v = BacktestVenue(0, 0)
    open_long(v)
    v.on_candle(mk(60_000, 85.0, 86.0, 80.0, 82.0))  # dibuka di bawah stop 90
    assert v.trades[0].exit_price == pytest.approx(85.0)


def test_pending_order_blocks_second_entry_and_end_cancels():
    v = BacktestVenue(0, 0)
    v.last_price = 100.0
    assert run(v.place_order(intent())).status == "FILLED"
    assert run(v.get_position()) is not None  # pending dianggap posisi terbuka
    assert run(v.place_order(intent())).status == "REJECTED"
    v.flatten(100.0, "end_of_data", 1)
    assert v.pending is None and v.trades == []  # order tertunda dibatalkan, tidak ada trade palsu


def test_flatten_open_position_records_costs():
    v = BacktestVenue(10, 5)
    open_long(v)
    v.flatten(105.0, "end_of_data", 5)
    t = v.trades[0]
    assert t.reason == "end_of_data" and t.exit_price == pytest.approx(105 * 0.999)
