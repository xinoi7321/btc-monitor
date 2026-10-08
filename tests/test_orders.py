import asyncio
import time

from app.execution.paper import PaperVenue
from app.models import Signal, now_ms
from app.orders.manager import OrderManager
from app.orders.risk import RiskConfig, floor_to_step, position_size
from app.state import AppState
from app.storage.sqlite_store import SqliteStore


def setup(**risk):
    store, state, venue = SqliteStore(":memory:"), AppState(), PaperVenue(0, 0)
    mgr = OrderManager(venue, store, RiskConfig(**risk), state, feed_stale_sec=20)
    state.touch_trade(100.0, now_ms())
    venue.on_price(100.0)
    return store, state, venue, mgr


def sig(side="LONG", price=100.0, atr=2.0, **kw):
    s = Signal("t", "1m", side, 0.8, price, 0, atr, **kw)
    return s


def run(c):
    return asyncio.run(c)


def test_sizing_respects_risk_and_notional():
    cfg = RiskConfig(equity_usd=1000, risk_per_trade_pct=1.0, atr_stop_mult=1.0, max_notional_usd=500)
    # risiko 10 USD, stop 2 -> 5 unit, notional 500 pas
    assert position_size(1000, 100, 2, cfg) == 5.0
    cfg.max_notional_usd = 250
    assert position_size(1000, 100, 2, cfg) == 2.5
    assert floor_to_step(0.12349, 0.0001) == 0.1234


def test_order_filled_with_sl_tp_and_take_profit_hit():
    store, state, venue, mgr = setup(qty_step=0.01, min_qty=0.01, cooldown_sec=0)
    s = sig()
    store.save_signal(s)
    res = run(mgr.on_signal(s))
    assert res.status == "FILLED"
    pos = run(venue.get_position())
    assert pos.stop == 100 - 2 * 1.5 and pos.take_profit == 100 + 2 * 1.5 * 2
    venue.on_price(107.0)  # TP kena
    assert run(venue.get_position()) is None and mgr.daily_pnl > 0


def test_rejections():
    store, state, venue, mgr = setup(qty_step=0.01, min_qty=0.01, cooldown_sec=300)
    # kedaluwarsa
    old = sig(); old.created_at = now_ms() - 60_000
    assert run(mgr.on_signal(old)) is None and old.status == "rejected:signal_expired"
    # sukses lalu cooldown / position_open
    assert run(mgr.on_signal(sig())).status == "FILLED"
    s2 = sig()
    run(mgr.on_signal(s2))
    assert s2.status == "rejected:cooldown"
    # kill switch
    state.engage_kill("manual")
    s3 = sig()
    run(mgr.on_signal(s3))
    assert s3.status.startswith("rejected:kill_switch")


def test_feed_unhealthy_and_deviation():
    store, state, venue, mgr = setup(qty_step=0.01, min_qty=0.01, cooldown_sec=0)
    state.last_trade_local = time.monotonic() - 100
    s = sig(); run(mgr.on_signal(s))
    assert s.status == "rejected:feed_unhealthy"
    state.touch_trade(100.0, now_ms())
    s = sig(price=101.0)  # venue 100 vs ref 101 = 99 bps
    run(mgr.on_signal(s))
    assert s.status.startswith("rejected:price_deviation")


def test_daily_loss_triggers_kill():
    store, state, venue, mgr = setup(qty_step=0.01, min_qty=0.01, cooldown_sec=0,
                                     max_daily_loss_usd=1.0, risk_per_trade_pct=5.0)
    run(mgr.on_signal(sig()))
    venue.on_price(90.0)  # stop kena -> rugi > 1 USD
    assert state.kill_switch and state.kill_reason == "daily_loss_limit"
