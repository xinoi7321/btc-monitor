"""Smoke uji live-engine (paper) di data 15m riil: verifikasi jalur confirm
Engine.handle_closed_candle — bukan order nyata."""
import asyncio, datetime as dt
from app.config import Settings
from app.engine import Engine
from app.models import now_ms
from app.storage.sqlite_store import SqliteStore
from app.ingestion.binance_rest import BinanceRest


def iso(s):
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return int(t.replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


async def main():
    s = Settings(intervals=("15m",), db_path=":memory:", cooldown_sec=0,
                 min_confidence=0.7, min_qty=0.001, qty_step=0.001,
                 feed_stale_sec=10 ** 9, paper_slippage_bps=1.0,
                 paper_fee_bps=0.0, entry_confirm=True,
                 max_deviation_bps=10000.0,
                 min_volume_zscore=0.5, trend_filter=True)
    eng = Engine(s, store=SqliteStore(":memory:"))
    await eng.rest.close()  # engine bikin rest tapi tak dipakai (feed candle manual)
    rest = BinanceRest("https://data-api.binance.vision")
    candles = await rest.backfill("BTCUSDT", "15m", iso("2026-09-22"), iso("2026-10-06"))
    await rest.close()
    print(f"[fetch] {len(candles)} candle 15m", flush=True)

    for c in candles:
        eng.state.touch_trade(c.close, now_ms())
        eng.venue.on_price(c.close)
        eng.store.upsert_candles([c])
        await eng.handle_closed_candle(c)

    orders = eng.store.list_orders()
    sigs = eng.store.list_signals()
    filled = [o for o in orders if o["status"] == "FILLED"]
    print(f"signals saved: {len(sigs)} | FILLED: {len(filled)} "
          f"| BUY {sum(1 for o in filled if o['side']=='BUY')} "
          f"| SELL {sum(1 for o in filled if o['side']=='SELL')}")
    print(f"pending tersisa: {len(eng._pending)} | realized_total: {eng.manager.realized_total:.2f}")
    await eng.stop()


asyncio.run(main())
