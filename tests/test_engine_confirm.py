"""Verifikasi live Engine entry_confirm: sinyal ditunda, masuk hanya di candle
berikutnya yang konfirmasi follow-through; jika tidak konfirmasi, dibatalkan."""
import asyncio

from app.config import Settings
from app.engine import Engine
from app.models import now_ms
from app.storage.sqlite_store import SqliteStore
from tests.helpers import make_candles


def _svc():
    return Settings(intervals=("1m",), db_path=":memory:", cooldown_sec=0,
                     min_confidence=0.5, min_qty=0.001, qty_step=0.001,
                     feed_stale_sec=10 ** 9, paper_slippage_bps=1.0,
                     paper_fee_bps=0.0, entry_confirm=True,
                     max_deviation_bps=10000.0)


def _series(extra_close):
    flat = [100 + (0.5 if i % 2 else -0.5) for i in range(38)]
    return make_candles(flat + [97.0, 104.0, extra_close], interval="1m", vol=1.0)


def _run(coro):
    return asyncio.run(coro)


def _feed(eng, c):
    """Simulasi feed baru sebelum candle tertutup (health + price)."""
    eng.state.touch_trade(c.close, now_ms())
    eng.venue.on_price(c.close)


def test_confirm_places_entry_on_followthrough():
    cs = _series(108.0)            # candle 0..38 flat, 39 = engulfing(104), 40 = follow-up up(108)
    s = _svc()
    eng = Engine(s, store=SqliteStore(":memory:"))
    eng.store.upsert_candles(cs[:39])  # histori sampai sebelum candle engulfing
    _feed(eng, cs[39])
    _run(eng.handle_closed_candle(cs[39]))   # -> pending
    assert len(eng.store.list_orders()) == 0
    _feed(eng, cs[40])
    _run(eng.handle_closed_candle(cs[40]))   # -> confirm True -> place
    orders = eng.store.list_orders()
    assert len(orders) == 1 and orders[0]["side"] == "BUY" and orders[0]["status"] == "FILLED"
    _run(eng.stop())


def test_confirm_drops_when_no_followthrough():
    cs = _series(99.0)            # candle konfirmasi turun, tidak follow-through
    s = _svc()
    eng = Engine(s, store=SqliteStore(":memory:"))
    eng.store.upsert_candles(cs[:39])
    _feed(eng, cs[39])
    _run(eng.handle_closed_candle(cs[39]))   # pending
    _feed(eng, cs[40])
    _run(eng.handle_closed_candle(cs[40]))   # confirm False -> drop
    assert len(eng.store.list_orders()) == 0
    sigs = [x for x in eng.store.list_signals()]
    assert any(x["status"] == "dropped_confirmation" for x in sigs)
    _run(eng.stop())
