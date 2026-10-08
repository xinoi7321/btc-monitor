"""Simulasi end-to-end offline: REST palsu + trade sintetis -> candle -> sinyal -> order paper."""
import asyncio

from app.config import Settings
from app.engine import Engine
from app.models import INTERVAL_MS, Trade, now_ms
from app.storage.sqlite_store import SqliteStore
from tests.helpers import make_candles


class FakeRest:
    def __init__(self, candles):
        self.candles = candles

    async def backfill(self, symbol, interval, start_time, end_time=None):
        return [c for c in self.candles if c.open_time >= start_time]

    async def close(self):
        pass


def test_backfill_then_trades_produce_signal_and_order():
    step = INTERVAL_MS["1m"]
    base = (now_ms() // step) * step - 50 * step
    closes = [100 + (0.5 if i % 2 else -0.5) for i in range(39)] + [97.0]
    hist = make_candles(closes, start=base)  # 40 candle sampai base+39*step
    s = Settings(intervals=("1m",), db_path=":memory:", cooldown_sec=0, qty_step=0.001,
                  min_qty=0.001, backfill_candles=100, min_confidence=0.5, feed_stale_sec=60,
                  entry_confirm=False)
    eng = Engine(s, rest=FakeRest(hist), store=SqliteStore(":memory:"))

    async def go():
        await eng.sync_history()
        assert len(eng.store.get_candles("BTCUSDT", "1m", 100)) == 40
        # candle ke-41 (bullish engulfing) dibangun dari trade, lalu ditutup trade berikutnya
        t0 = base + 40 * step
        tid = 1
        for dt, px in [(1_000, 97.0), (20_000, 105.0), (40_000, 104.0), (58_000, 104.0)]:
            eng.on_trade(Trade(tid, px, 1.0, t0 + dt)); tid += 1
        eng.on_trade(Trade(tid, 104.0, 1.0, t0 + step + 1_000))  # menutup candle
        c = eng.queue.get_nowait()
        await eng.handle_closed_candle(c)

    asyncio.run(go())
    orders = eng.store.list_orders()
    sigs = eng.store.list_signals()
    assert any(x["pattern"] == "bullish_engulfing" for x in sigs)
    assert len(orders) == 1 and orders[0]["status"] == "FILLED" and orders[0]["side"] == "BUY"
