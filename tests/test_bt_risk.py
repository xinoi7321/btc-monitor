"""Sizing, batas notional, cooldown & batas rugi harian (jam simulasi), serta satu posisi."""
import asyncio

import pytest

from app.backtesting.runner import run_engine_period
from app.backtesting.venue import BacktestVenue
from app.execution.paper import PaperVenue
from app.models import Signal, now_ms, simulated_clock
from app.orders.manager import OrderManager
from app.orders.risk import RiskConfig, position_size
from app.state import AppState
from app.storage.sqlite_store import SqliteStore
from tests.bt_helpers import DAY0, T0, bt_settings, engulf_series, flat, mk
from tests.helpers import make_candles


def run(c):
    return asyncio.run(c)


def test_position_size_matches_risk_formula_and_notional_cap():
    s, cfg = bt_settings(equity=1000.0, risk_per_trade_pct=1.0, max_notional_usd=10_000.0)
    res = run(run_engine_period(s, cfg, engulf_series(tail=[(104.0, 105.0, 103.5, 104.5)]), [], "pattern"))
    sig = next(x for x in res["signals"] if x["status"] == "ordered")
    expected = position_size(1000.0, sig["ref_price"], sig["atr"], RiskConfig.from_settings(s))
    assert res["trades"][0].qty == pytest.approx(expected) and expected > 0

    s2, cfg2 = bt_settings(equity=1000.0, risk_per_trade_pct=1.0, max_notional_usd=50.0)
    res2 = run(run_engine_period(s2, cfg2, engulf_series(tail=[(104.0, 105.0, 103.5, 104.5)]), [], "pattern"))
    assert res2["trades"][0].notional <= 50.0 * 1.01


def test_only_one_position_at_a_time():
    # engulfing kedua muncul saat posisi pertama masih terbuka
    closes = flat(38) + [97.0, 104.0, 102.0, 105.0, 105.2]
    s, cfg = bt_settings()
    res = run(run_engine_period(s, cfg, make_candles(closes, start=T0, spread=0.5), [], "pattern"))
    assert res["signal_status"].get("ordered") == 1
    assert res["signal_status"].get("rejected:position_open", 0) >= 1


def _manager(**risk):
    venue, state, store = BacktestVenue(0, 0), AppState(), SqliteStore(":memory:")
    state.touch_trade(100.0, 1)
    venue.last_price = 100.0
    mgr = OrderManager(venue, store, RiskConfig(min_qty=0.001, qty_step=0.001, max_deviation_bps=1e4, **risk),
                       state, feed_stale_sec=10 ** 9)
    return venue, state, mgr


def _sig(created):
    return Signal("t", "1m", "LONG", 0.9, 100.0, 0, 2.0, ttl_sec=10 ** 6, created_at=created)


def test_cooldown_uses_simulated_clock_not_wall_clock():
    venue, state, mgr = _manager(cooldown_sec=3600)
    t = [DAY0]
    with simulated_clock(lambda: t[0]):
        assert run(mgr.on_signal(_sig(t[0]))).status == "FILLED"
        venue.begin_candle(mk(t[0], 100, 100, 100, 100))
        venue.flatten(100.0, "x", t[0])
        t[0] += 10 * 60_000  # 10 menit simulasi (dalam wall-clock hanya ms)
        s2 = _sig(t[0]); run(mgr.on_signal(s2))
        assert s2.status == "rejected:cooldown"
        t[0] += 51 * 60_000  # total 61 menit
        assert run(mgr.on_signal(_sig(t[0]))).status == "FILLED"


def test_daily_loss_limit_blocks_then_releases_next_utc_day():
    # sinyal 1 sebelum tengah malam, rugi besar -> kill; sinyal 2 setelah tengah malam
    start = DAY0 - 45 * 60_000
    base = engulf_series(start=start, tail=[(104.0, 104.5, 103.5, 104.2), (104.2, 104.3, 80.0, 80.0)])
    quiet = make_candles(flat(40, 80.0) + [77.0, 83.0], start=base[-1].open_time + 60_000, spread=0.5)
    kw = dict(risk_per_trade_pct=5.0, max_daily_loss_usd=10.0)
    s, cfg = bt_settings(kill_resume="next_day", **kw)
    r1 = run(run_engine_period(s, cfg, base + quiet, [], "pattern"))
    assert [e["action"] for e in r1["kill_events"]][:2] == ["engaged", "released_next_day"]
    assert len(r1["trades"]) == 2
    s2, cfg2 = bt_settings(kill_resume="never", **kw)
    r2 = run(run_engine_period(s2, cfg2, base + quiet, [], "pattern"))
    assert len(r2["trades"]) == 1
    assert any(k.startswith("rejected:kill_switch") for k in r2["signal_status"])


def test_simulated_clock_restores_wall_clock():
    with simulated_clock(lambda: 5):
        assert now_ms() == 5
    assert now_ms() > 1_700_000_000_000


def test_paper_venue_unchanged():
    v = PaperVenue(1.0, 2.0)
    assert v.last_price is None and not hasattr(v, "begin_candle")
