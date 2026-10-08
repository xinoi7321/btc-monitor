from __future__ import annotations

from ..models import OrderIntent, OrderResult, Position
from .base import ExecutionVenue


class PaperVenue(ExecutionVenue):
    """Simulasi eksekusi: fill market di harga terakhir +- slippage, SL/TP dicek tiap trade."""

    name = "paper"

    def __init__(self, slippage_bps: float = 1.0, fee_bps: float = 2.0) -> None:
        super().__init__()
        self.slippage_bps = slippage_bps
        self.fee_bps = fee_bps
        self.last_price: float | None = None
        self.position: Position | None = None
        self.entry_fee = 0.0

    def on_price(self, price: float) -> None:
        self.last_price = price
        p = self.position
        if p is None:
            return
        if p.side == "LONG":
            if price <= p.stop:
                self._close(p.stop, "stop_loss")
            elif price >= p.take_profit:
                self._close(p.take_profit, "take_profit")
        else:
            if price >= p.stop:
                self._close(p.stop, "stop_loss")
            elif price <= p.take_profit:
                self._close(p.take_profit, "take_profit")

    def on_bar(self, high: float, low: float, close: float) -> None:
        """Evaluasi SL/TP pada resolusi candle (untuk backtest). Tick-level `on_price`
        lebih halus; ini paksa exit jika low/high menyentuh stop/take profit dalam satu bar."""
        self.last_price = close
        p = self.position
        if p is None:
            return
        if p.side == "LONG":
            if low <= p.stop:
                self._close(p.stop, "stop_loss")
            elif high >= p.take_profit:
                self._close(p.take_profit, "take_profit")
        else:
            if high >= p.stop:
                self._close(p.stop, "stop_loss")
            elif low <= p.take_profit:
                self._close(p.take_profit, "take_profit")

    def _close(self, price: float, reason: str) -> float:
        p = self.position
        assert p is not None
        direction = 1 if p.side == "LONG" else -1
        gross = (price - p.entry) * p.qty * direction
        exit_fee = price * p.qty * self.fee_bps / 1e4
        pnl = gross - self.entry_fee - exit_fee
        self.position = None
        self.entry_fee = 0.0
        if self.on_position_closed:
            self.on_position_closed(pnl, reason)
        return pnl

    async def place_order(self, intent: OrderIntent) -> OrderResult:
        if self.last_price is None:
            return OrderResult(intent.client_order_id, "REJECTED", reason="no_price")
        if self.position is not None:
            return OrderResult(intent.client_order_id, "REJECTED", reason="position_open")
        slip = self.slippage_bps / 1e4
        buy = intent.side == "BUY"
        fill = self.last_price * (1 + slip if buy else 1 - slip)
        self.entry_fee = fill * intent.qty * self.fee_bps / 1e4
        self.position = Position(intent.symbol, "LONG" if buy else "SHORT", intent.qty, fill,
                                 intent.stop_price, intent.take_profit)
        return OrderResult(intent.client_order_id, "FILLED", intent.qty, fill)

    async def get_position(self) -> Position | None:
        return self.position

    async def close_position(self, reason: str = "manual") -> OrderResult | None:
        if self.position is None or self.last_price is None:
            return None
        p = self.position
        slip = self.slippage_bps / 1e4
        px = self.last_price * (1 - slip if p.side == "LONG" else 1 + slip)
        qty = p.qty
        self._close(px, reason)
        return OrderResult(f"close-{reason}", "FILLED", qty, px, reason)

    async def get_price(self) -> float | None:
        return self.last_price
