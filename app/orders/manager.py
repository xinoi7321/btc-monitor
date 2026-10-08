from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from ..execution.base import ExecutionVenue
from ..models import OrderIntent, OrderResult, Signal, now_ms
from ..state import AppState
from ..storage.sqlite_store import SqliteStore
from .risk import RiskConfig, position_size

log = logging.getLogger("orders")


class OrderManager:
    """Gerbang risiko antara sinyal dan venue. Urutan cek: kill switch -> feed -> kedaluwarsa
    -> batas rugi harian -> cooldown -> posisi terbuka -> deviasi harga -> ukuran."""

    MAX_CONSECUTIVE_FAILURES = 3

    def __init__(self, venue: ExecutionVenue, store: SqliteStore, risk: RiskConfig,
                 state: AppState, feed_stale_sec: int = 20) -> None:
        self.venue = venue
        self.store = store
        self.risk = risk
        self.state = state
        self.feed_stale_sec = feed_stale_sec
        self.daily_pnl = 0.0
        self.realized_total = 0.0
        self._day = self._today()
        self._last_order_ms = 0
        self._failures = 0
        self.venue.on_position_closed = self.on_position_closed

    @staticmethod
    def _today() -> str:
        return datetime.fromtimestamp(now_ms() / 1000, timezone.utc).strftime("%Y-%m-%d")

    def _roll_day(self) -> None:
        if self._today() != self._day:
            self._day = self._today()
            self.daily_pnl = 0.0

    def on_position_closed(self, pnl: float, reason: str) -> None:
        self._roll_day()
        self.daily_pnl += pnl
        self.realized_total += pnl
        log.info("Posisi tutup (%s) pnl=%.2f harian=%.2f", reason, pnl, self.daily_pnl)
        if self.daily_pnl <= -self.risk.max_daily_loss_usd:
            self.state.engage_kill("daily_loss_limit")

    def _precheck(self, sig: Signal) -> str | None:
        self._roll_day()
        if self.state.kill_switch:
            return f"kill_switch:{self.state.kill_reason}"
        age = self.state.feed_age_sec()
        if age is None or age > self.feed_stale_sec:
            return "feed_unhealthy"
        if now_ms() - sig.created_at > sig.ttl_sec * 1000:
            return "signal_expired"
        if self.daily_pnl <= -self.risk.max_daily_loss_usd:
            return "daily_loss_limit"
        if now_ms() - self._last_order_ms < self.risk.cooldown_sec * 1000:
            return "cooldown"
        return None

    async def on_signal(self, sig: Signal) -> OrderResult | None:
        self.state.counters["signals"] += 1
        reason = self._precheck(sig)
        if reason is None:
            try:
                if await self.venue.get_position() is not None:
                    reason = "position_open"
            except Exception as e:  # noqa: BLE001
                reason = f"venue_error:{e}"
        if reason is None:
            px = await self.venue.get_price()
            if px is None:
                reason = "no_venue_price"
            else:
                dev = abs(px - sig.ref_price) / sig.ref_price * 1e4
                if dev > self.risk.max_deviation_bps:
                    reason = f"price_deviation:{dev:.1f}bps"
        if reason is not None:
            return self._reject(sig, reason)

        equity = self.risk.equity_usd + self.realized_total
        qty = position_size(equity, sig.ref_price, sig.atr, self.risk)
        if qty < self.risk.min_qty:
            return self._reject(sig, "qty_too_small")

        dist = sig.atr * self.risk.atr_stop_mult
        long = sig.side == "LONG"
        intent = OrderIntent(
            client_order_id=f"bm-{uuid.uuid4().hex[:16]}",
            symbol=self.venue_symbol(sig),
            side="BUY" if long else "SELL",
            qty=qty,
            ref_price=sig.ref_price,
            stop_price=sig.ref_price - dist if long else sig.ref_price + dist,
            take_profit=sig.ref_price + dist * self.risk.rr_ratio if long
            else sig.ref_price - dist * self.risk.rr_ratio,
            signal_id=sig.signal_id,
        )
        try:
            result = await self.venue.place_order(intent)
        except Exception as e:  # noqa: BLE001
            result = OrderResult(intent.client_order_id, "REJECTED", reason=f"exception:{e}")

        self._last_order_ms = now_ms()
        self.store.save_order(intent, result)
        self.state.counters["orders"] += 1
        if result.status == "FILLED":
            self._failures = 0
            self._set_status(sig, "ordered")
        else:
            self._failures += 1
            self._set_status(sig, f"order_rejected:{result.reason}")
            if self._failures >= self.MAX_CONSECUTIVE_FAILURES:
                self.state.engage_kill("consecutive_order_failures")
        return result

    @staticmethod
    def venue_symbol(sig: Signal) -> str:
        return "BTC"  # nama simbol di venue; sesuaikan di adaptor Lighter

    def _set_status(self, sig: Signal, status: str) -> None:
        sig.status = status
        self.store.update_signal_status(sig.signal_id, status)

    def _reject(self, sig: Signal, reason: str) -> None:
        self.state.counters["rejected"] += 1
        self._set_status(sig, f"rejected:{reason}")
        log.info("Sinyal %s ditolak: %s", sig.signal_id, reason)
        return None
