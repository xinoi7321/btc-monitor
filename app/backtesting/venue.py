"""Venue simulasi konservatif untuk backtest (turunan PaperVenue; PaperVenue sendiri tidak diubah).

Aturan eksekusi (semua ditulis juga di hasil JSON -> `assumptions`):
  * ENTRY   fill_model="next_open" (default): order dari sinyal di close candle t terisi di OPEN candle
            t+1, harga +/- slippage (merugikan). "signal_close" = terisi di close candle t (lebih optimis).
  * EXIT    Semua exit membayar slippage merugikan + fee (taker) -- termasuk take-profit (anggapan
            konservatif: order limit bisa tidak terisi penuh, tidak ada insentif harga lebih baik).
  * SL/TP   dicek pada resolusi candle. Bila SL dan TP sama-sama tersentuh dalam SATU candle,
            urutan intrabar tidak diketahui -> yang dianggap terjadi adalah STOP-LOSS (kasus terburuk).
  * GAP     bila candle dibuka melewati stop, exit di open (lebih buruk dari stop), bukan di harga stop.
  * Biaya   fee_bps dikenakan di sisi entry dan exit atas notional. Funding perp tidak dimodelkan.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from ..execution.paper import PaperVenue
from ..models import Candle, OrderIntent, OrderResult, Position, now_ms


@dataclass
class TradeRecord:
    side: str
    qty: float
    entry_time: int
    exit_time: int
    entry_ref: float    # harga acuan sebelum slippage
    entry_price: float  # harga fill setelah slippage
    exit_ref: float
    exit_price: float
    reason: str
    gross_pnl: float    # (exit_price - entry_price) * qty * arah; slippage sudah terkandung, fee belum
    fees: float
    slippage: float     # biaya slippage eksplisit (entry + exit), informasi: sudah ada di gross_pnl
    net_pnl: float
    notional: float

    def to_dict(self) -> dict:
        return asdict(self)


class BacktestVenue(PaperVenue):
    name = "backtest"

    def __init__(self, slippage_bps: float, fee_bps: float, fill_model: str = "next_open") -> None:
        super().__init__(slippage_bps, fee_bps)
        if fill_model not in ("next_open", "signal_close"):
            raise ValueError("fill_model harus 'next_open' atau 'signal_close'")
        self.fill_model = fill_model
        self.pending: OrderIntent | None = None
        self.trades: list[TradeRecord] = []
        self.fees_total = 0.0
        self.slippage_total = 0.0
        self._meta: dict = {}

    # ---- antarmuka ExecutionVenue (dipanggil OrderManager) ----
    async def place_order(self, intent: OrderIntent) -> OrderResult:
        if self.last_price is None:
            return OrderResult(intent.client_order_id, "REJECTED", reason="no_price")
        if self.position is not None or self.pending is not None:
            return OrderResult(intent.client_order_id, "REJECTED", reason="position_open")
        if self.fill_model == "signal_close":
            self._open(intent, self.last_price, now_ms())
            return OrderResult(intent.client_order_id, "FILLED", intent.qty, self.position.entry)
        self.pending = intent  # terisi di open candle berikut; harga di hasil hanyalah perkiraan
        return OrderResult(intent.client_order_id, "FILLED", intent.qty, self.last_price)

    async def get_position(self) -> Position | None:
        if self.position is not None:
            return self.position
        i = self.pending
        if i is not None:  # order menunggu fill dianggap posisi terbuka (mencegah entry ganda)
            return Position(i.symbol, "LONG" if i.side == "BUY" else "SHORT", i.qty,
                            i.ref_price, i.stop_price, i.take_profit)
        return None

    async def close_position(self, reason: str = "manual") -> OrderResult | None:
        self.pending = None
        if self.position is None or self.last_price is None:
            return None
        qty = self.position.qty
        self._close(self.last_price, reason, now_ms())
        return OrderResult(f"close-{reason}", "FILLED", qty, self.last_price)

    # ---- dipanggil runner per candle ----
    def begin_candle(self, c: Candle) -> None:
        """Awal candle: order yang menunggu terisi di OPEN candle ini."""
        if self.pending is not None:
            intent, self.pending = self.pending, None
            self._open(intent, c.open, c.open_time)

    def on_candle(self, c: Candle) -> None:
        """Evaluasi SL/TP pada candle ini. SL didahulukan bila keduanya tersentuh."""
        self.last_price = c.close
        p = self.position
        if p is None:
            return
        if p.side == "LONG":
            if c.low <= p.stop:
                self._close(min(p.stop, c.open), "stop_loss", c.close_time)
            elif c.high >= p.take_profit:
                self._close(p.take_profit, "take_profit", c.close_time)
        else:
            if c.high >= p.stop:
                self._close(max(p.stop, c.open), "stop_loss", c.close_time)
            elif c.low <= p.take_profit:
                self._close(p.take_profit, "take_profit", c.close_time)

    def flatten(self, ref_price: float, reason: str, ts: int) -> None:
        """Ratakan posisi dan batalkan order tertunda (akhir data / gap data)."""
        self.pending = None
        if self.position is not None:
            self._close(ref_price, reason, ts)

    def unrealized(self, price: float) -> float:
        p = self.position
        if p is None:
            return 0.0
        return (price - p.entry) * p.qty * (1 if p.side == "LONG" else -1)

    # ---- internal ----
    def _open(self, intent: OrderIntent, ref: float, ts: int) -> None:
        slip = self.slippage_bps / 1e4
        buy = intent.side == "BUY"
        fill = ref * (1 + slip if buy else 1 - slip)
        fee = fill * intent.qty * self.fee_bps / 1e4
        self.entry_fee = fee
        self.position = Position(intent.symbol, "LONG" if buy else "SHORT", intent.qty, fill,
                                 intent.stop_price, intent.take_profit, ts)
        self._meta = {"ref": ref, "ts": ts, "slip_cost": abs(fill - ref) * intent.qty,
                      "notional": fill * intent.qty}

    def _close(self, price: float, reason: str, ts: int | None = None) -> float:  # type: ignore[override]
        p = self.position
        assert p is not None
        ts = ts if ts is not None else now_ms()
        slip = self.slippage_bps / 1e4
        long = p.side == "LONG"
        exit_px = price * (1 - slip) if long else price * (1 + slip)
        direction = 1 if long else -1
        gross = (exit_px - p.entry) * p.qty * direction
        exit_fee = exit_px * p.qty * self.fee_bps / 1e4
        fees = self.entry_fee + exit_fee
        slip_cost = self._meta["slip_cost"] + abs(exit_px - price) * p.qty
        net = gross - fees
        self.trades.append(TradeRecord(
            p.side, p.qty, self._meta["ts"], ts, self._meta["ref"], p.entry, price, exit_px, reason,
            gross, fees, slip_cost, net, self._meta["notional"]))
        self.fees_total += fees
        self.slippage_total += slip_cost
        self.position = None
        self.entry_fee = 0.0
        self._meta = {}
        if self.on_position_closed:
            self.on_position_closed(net, reason)
        return net
