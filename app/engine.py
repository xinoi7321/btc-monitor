from __future__ import annotations

import asyncio
import logging

from dataclasses import replace
from .aggregation.candle_aggregator import CandleAggregator
from .config import Settings
from .execution.base import ExecutionVenue
from .execution.router import build_venue
from .ingestion.binance_rest import BinanceRest
from .ingestion.binance_ws import TradeStream
from .models import INTERVAL_MS, Candle, Signal, Trade, now_ms
from .orders.manager import OrderManager
from .orders.risk import RiskConfig
from .patterns.engine import PatternEngine
from .state import AppState
from .storage.sqlite_store import SqliteStore

log = logging.getLogger("engine")


class Engine:
    """Merangkai: REST (historis) + WS trade (realtime) -> aggregator -> store -> pattern
    -> order manager -> venue."""

    def __init__(self, s: Settings, rest: BinanceRest | None = None,
                 store: SqliteStore | None = None,
                 venue: ExecutionVenue | None = None) -> None:
        self.s = s
        self.state = AppState()
        self.store = store or SqliteStore(s.db_path)
        self.rest = rest or BinanceRest(s.rest_base)
        self.venue = venue if venue is not None else build_venue(s)
        self.manager = OrderManager(self.venue, self.store, RiskConfig.from_settings(s),
                                    self.state, s.feed_stale_sec)
        self.patterns = PatternEngine(min_confidence=s.min_confidence, ttl_sec=s.signal_ttl_sec)
        self.aggs = {iv: CandleAggregator(s.symbol, iv) for iv in s.intervals}
        self.stream = TradeStream(s.ws_base, s.symbol, self.on_trade, self._on_ws_connect)
        self.queue: asyncio.Queue[Candle] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._sync_lock = asyncio.Lock()
        self.entry_confirm = s.entry_confirm
        # sinyal yang ditunda per interval menunggu konfirmasi next-bar
        self._pending: dict[str, Signal] = {}

    # ---------- lifecycle ----------
    async def start(self) -> None:
        await self.sync_history()
        for coro in (self.stream.run(), self._candle_worker(), self._flush_loop(),
                     self._reconcile_loop(), self._watchdog(), self.venue.monitor()):
            self._tasks.append(asyncio.create_task(coro))

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.rest.close()

    # ---------- historis (REST) ----------
    async def sync_history(self) -> None:
        """Isi/tambal candle closed dari REST. Aman dipanggil berulang (upsert)."""
        async with self._sync_lock:
            for iv in self.s.intervals:
                step = INTERVAL_MS[iv]
                last = self.store.last_open_time(self.s.symbol, iv)
                floor = now_ms() - self.s.backfill_candles * step
                start = floor if last is None else max(last + step, floor)
                try:
                    candles = await self.rest.backfill(self.s.symbol, iv, start)
                except Exception as e:  # noqa: BLE001
                    log.error("Backfill %s gagal: %s", iv, e)
                    continue
                self.store.upsert_candles(candles)
                log.info("Backfill %s: %d candle", iv, len(candles))

    async def reconcile(self) -> None:
        """REST dianggap sumber kebenaran: timpa 5 candle terakhir hasil agregasi WS."""
        for iv in self.s.intervals:
            step = INTERVAL_MS[iv]
            try:
                candles = await self.rest.backfill(self.s.symbol, iv, now_ms() - 6 * step)
            except Exception as e:  # noqa: BLE001
                log.warning("Reconcile %s gagal: %s", iv, e)
                continue
            self.store.upsert_candles(candles)

    async def _on_ws_connect(self) -> None:
        # Setiap (re)connect: tambal gap selama socket mati (upsert, aman diulang).
        asyncio.create_task(self.sync_history())

    # ---------- realtime ----------
    def on_trade(self, t: Trade) -> None:
        self.state.touch_trade(t.price, t.ts)
        self.venue.on_price(t.price)
        for iv, agg in self.aggs.items():
            for c in agg.on_trade(t):
                self.queue.put_nowait(c)
            self.state.live[iv] = agg.current

    async def _candle_worker(self) -> None:
        while True:
            c = await self.queue.get()
            try:
                await self.handle_closed_candle(c)
            except Exception:  # noqa: BLE001
                log.exception("Gagal memproses candle %s", c.open_time)

    async def handle_closed_candle(self, c: Candle) -> None:
        iv = c.interval
        self.store.upsert_candles([c])

        # selesaikan sinyal yang sedang menunggu konfirmasi pada interval ini
        if iv in self._pending:
            sig = self._pending.pop(iv)
            if self._confirm(sig, c):
                delayed = replace(sig, ref_price=c.open, created_at=now_ms(), ttl_sec=60)
                self.store.save_signal(delayed)
                log.info("Sinyal %s konfirmasi OK; entry open candle berikutnya %.2f",
                         sig.signal_id, c.open)
                await self.manager.on_signal(delayed)
            else:
                self.store.update_signal_status(sig.signal_id, "dropped_confirmation")
                log.info("Sinyal %s dibatalkan confirmation", sig.signal_id)
            return

        history = self.store.get_candles(c.symbol, iv, limit=300)
        raw = self.patterns.evaluate(history)
        chosen = self.patterns.select(raw)
        for s in raw:
            self.store.save_signal(s)
        if chosen is None:
            return
        if self.entry_confirm:
            self._pending[iv] = chosen
            log.info("Sinyal %s %s %s conf=%.2f; menunggu confirm next-bar",
                     chosen.timeframe, chosen.pattern, chosen.side, chosen.confidence)
        else:
            log.info("Sinyal %s %s %s conf=%.2f", chosen.timeframe, chosen.pattern,
                     chosen.side, chosen.confidence)
            await self.manager.on_signal(chosen)

    @staticmethod
    def _confirm(sig: Signal, c: Candle) -> bool:
        """Next-bar follow-through: candle konfirmasi menutup di arah sinyal."""
        if sig.side == "LONG":
            return c.close > c.open and c.close > sig.ref_price
        return c.close < c.open and c.close < sig.ref_price

    # ---------- background ----------
    async def _flush_loop(self) -> None:
        while True:
            await asyncio.sleep(1)
            t = now_ms()
            for iv, agg in self.aggs.items():
                for c in agg.flush(t):
                    self.queue.put_nowait(c)
                self.state.live[iv] = agg.current

    async def _reconcile_loop(self) -> None:
        while True:
            await asyncio.sleep(self.s.reconcile_sec)
            await self.reconcile()

    async def _watchdog(self) -> None:
        warned = False
        while True:
            await asyncio.sleep(5)
            age = self.state.feed_age_sec()
            stale = age is None or age > self.s.feed_stale_sec
            if stale and not warned:
                log.warning("Feed trade tidak sehat (umur=%s)", age)
            warned = stale
