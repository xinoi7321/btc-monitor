"""Backtester offline: replay candle historis -> PatternEngine -> PaperVenue.
Bukan live engine; pakai sama logic sizing/risk/pattern/paper-fill, tapi
dikendurikan per candle (bukan per trade tick).

PERINGATAN (legacy): backtester ini mengambil data dari REST, menonaktifkan cooldown dan batas rugi
harian, mengisi di harga close candle, dan tidak memisahkan periode pengembangan/uji. Hasilnya
tidak bisa dijadikan bukti edge. Gunakan `python -m app.backtesting` (lihat README).

Pakai:
    python -m app.backtest --symbol BTCUSDT --interval 1m --days 30
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import statistics
from dataclasses import dataclass, field, replace

from .config import Settings
from .execution.paper import PaperVenue
from .ingestion.binance_rest import BinanceRest
from .models import Candle, now_ms
from .orders.manager import OrderManager
from .orders.risk import RiskConfig
from .patterns.engine import PatternEngine
from .state import AppState
from .storage.sqlite_store import SqliteStore

log = logging.getLogger("backtest")

MIN_HISTORY = 40


@dataclass
class Report:
    symbol: str
    interval: str
    n_candles: int = 0
    n_signals_raw: int = 0
    n_signals_selected: int = 0
    n_rejected: int = 0
    n_filled: int = 0
    n_tp: int = 0
    n_sl: int = 0
    realized_pnl: float = 0.0
    equity_curve: list[float] = field(default_factory=list)
    trades: list[dict] = field(default_factory=list)

    @property
    def wins(self) -> list[float]:
        return [t["pnl"] for t in self.trades if t["pnl"] > 0]

    @property
    def losses(self) -> list[float]:
        return [t["pnl"] for t in self.trades if t["pnl"] < 0]

    @property
    def winrate(self) -> float:
        fills = len(self.trades)
        return len(self.wins) / fills if fills else 0.0

    @property
    def avg_win(self) -> float:
        return statistics.fmean(self.wins) if self.wins else 0.0

    @property
    def avg_loss(self) -> float:
        return statistics.fmean(self.losses) if self.losses else 0.0

    @property
    def max_drawdown(self) -> float:
        if not self.equity_curve:
            return 0.0
        peak = self.equity_curve[0]
        dd = 0.0
        for v in self.equity_curve:
            peak = max(peak, v)
            dd = max(dd, peak - v)
        return dd

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "interval": self.interval,
            "candles": self.n_candles,
            "signals_raw": self.n_signals_raw,
            "signals_selected": self.n_signals_selected,
            "orders_filled": self.n_filled,
            "orders_rejected": self.n_rejected,
            "take_profits": self.n_tp,
            "stop_losses": self.n_sl,
            "realized_pnl_usd": round(self.realized_pnl, 2),
            "winrate": round(self.winrate, 4),
            "avg_win_usd": round(self.avg_win, 2),
            "avg_loss_usd": round(self.avg_loss, 2),
            "max_drawdown_usd": round(self.max_drawdown, 2),
        }


class Backtester:
    def __init__(self, settings: Settings, rest: BinanceRest | None = None, confirm: bool = False) -> None:
        self.s = settings
        self.confirm = confirm
        self.rest = rest or BinanceRest(settings.rest_base)
        self.store = SqliteStore(":memory:")
        self.state = AppState()
        self.venue = PaperVenue(settings.paper_slippage_bps, settings.paper_fee_bps)
        risk = RiskConfig.from_settings(settings)
        # backtest: non-aktifkan guard live agar seluruh periode terekam;
        # cooldown & limit rugi harian adalah fitur risk live, bukan keuntungan.
        risk.cooldown_sec = 0
        risk.max_daily_loss_usd = 1e12
        risk.atr_stop_mult = settings.atr_stop_mult
        risk.rr_ratio = settings.rr_ratio
        self.manager = OrderManager(self.venue, self.store, risk, self.state,
                                    feed_stale_sec=10**9)
        self.manager._last_order_ms = 0
        self.patterns = PatternEngine(
            min_confidence=settings.min_confidence, ttl_sec=10**9,
            trend_filter=settings.trend_filter, trend_lookback=settings.trend_lookback,
            volume_gate=settings.volume_gate, min_volume_zscore=settings.min_volume_zscore)
        self.report = Report(symbol=settings.symbol, interval=settings.intervals[0])
        # tangkap tiap penutupan posisi untuk statistik
        self.venue.on_position_closed = self._on_position_closed
        self._pending: Signal | None = None

    async def close(self) -> None:
        await self.rest.close()

    async def fetch(self, start_ms: int, end_ms: int) -> list[Candle]:
        return await self.rest.backfill(self.s.symbol, self.s.intervals[0], start_ms, end_ms)

    def _on_position_closed(self, pnl: float, reason: str) -> None:
        self.manager.on_position_closed(pnl, reason)
        self.report.realized_pnl = self.manager.realized_total
        if reason == "take_profit":
            self.report.n_tp += 1
        elif reason == "stop_loss":
            self.report.n_sl += 1
        self.report.trades.append({"pnl": pnl, "reason": reason})

    @staticmethod
    def _confirm(sig: Signal, c: Candle) -> bool:
        """Next-bar follow-through: candle berikutnya tutup & berada di arah sinyal."""
        if sig.side == "LONG":
            return c.close > c.open and c.close > sig.ref_price
        return c.close < c.open and c.close < sig.ref_price

    async def run(self, candles: list[Candle]) -> Report:
        rep = self.report
        if not candles:
            return rep
        rep.n_candles = len(candles)
        iv = candles[0].interval
        eq0 = self.s.equity_usd
        for idx, c in enumerate(candles):
            # histori tumbuh satu per satu (jangan pernah lihat masa depan)
            self.store.upsert_candles([c])
            # keluarkan posisi bila SL/TP terkena bar ini; on_bar juga set last_price
            self.venue.on_bar(c.high, c.low, c.close)
            # feed "sehat" agar precheck lolos
            self.state.touch_trade(c.close, now_ms())

            # resolve sinyal yang ditunda ke candle ini (confirm mode)
            if self._pending is not None and idx + 1 >= MIN_HISTORY:
                sig = self._pending
                self._pending = None
                if self._confirm(sig, c):
                    delayed = replace(sig, ref_price=c.open, created_at=now_ms())
                    self.store.save_signal(delayed)
                    await self.manager.on_signal(delayed)
                    if delayed.status == "ordered":
                        rep.n_filled += 1
                    elif delayed.status.startswith("rejected"):
                        rep.n_rejected += 1
                else:
                    self.store.update_signal_status(sig.signal_id, "dropped_confirmation")
                rep.equity_curve.append(eq0 + self.manager.realized_total)
                continue

            if idx + 1 < MIN_HISTORY:
                rep.equity_curve.append(eq0 + self.manager.realized_total)
                continue
            history = self.store.get_candles(self.s.symbol, iv, limit=300)
            if len(history) < MIN_HISTORY:
                rep.equity_curve.append(eq0 + self.manager.realized_total)
                continue
            raw = self.patterns.evaluate(history)
            rep.n_signals_raw += len(raw)
            chosen = self.patterns.select(raw)
            for s in raw:
                self.store.save_signal(s)
            if chosen is None:
                rep.equity_curve.append(eq0 + self.manager.realized_total)
                continue
            rep.n_signals_selected += 1
            if self.confirm:
                self._pending = chosen  # masuk hanya bila candle berikutnya konfirmasi
            else:
                await self.manager.on_signal(chosen)
                if chosen.status == "ordered":
                    rep.n_filled += 1
                elif chosen.status.startswith("rejected"):
                    rep.n_rejected += 1
            rep.equity_curve.append(eq0 + self.manager.realized_total)
        rep.realized_pnl = self.manager.realized_total
        return rep


def _parse_iso(s: str) -> int:
    import datetime as dt
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return int(t.timestamp() * 1000)


def _default_window(interval: str) -> tuple[int, int]:
    from .models import INTERVAL_MS
    end = now_ms()
    days = 14
    ms = INTERVAL_MS[interval] * 300  # batas atas aman
    start = end - max(days * 86_400_000, ms)
    return start, end


def cli() -> None:
    p = argparse.ArgumentParser(description="BTC Monitor backtester (Binance -> paper).")
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--interval", default="1m")
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--since", default=None, help="ISO 8601 start, contoh 2024-06-01T00:00:00Z")
    p.add_argument("--end", default=None, help="ISO 8601 end (out-of-sample window)")
    p.add_argument("--risk-per-trade", type=float, default=None)
    p.add_argument("--max-notional", type=float, default=None)
    p.add_argument("--confidence", type=float, default=0.7,
                   help="Ambang confidence minimum (default 0.7 = pola kuat).")
    p.add_argument("--atr-stop", type=float, default=None)
    p.add_argument("--rr", type=float, default=None)
    p.add_argument("--no-trend", dest="trend_filter", action="store_false")
    p.add_argument("--no-volume", dest="volume_gate", action="store_false")
    p.add_argument("--min-volume-zscore", type=float, default=0.5,
                   help="Syarat volume candle sinyal (z-score >= n).")
    p.add_argument("--confirm", dest="confirm", action="store_true",
                   help="Entry tunggu konfirmasi candle berikutnya (DEFAULT ON).")
    p.set_defaults(confirm=True)
    p.add_argument("--no-confirm", dest="confirm", action="store_false",
                   help="Masuk di candle pola (entry agresif, tidak disarankan).")
    p.add_argument("--json", dest="as_json", action="store_true")
    args = p.parse_args()

    s = Settings(symbol=args.symbol, intervals=(args.interval,),
                 rest_base="https://data-api.binance.vision",
                 cooldown_sec=0)
    if args.risk_per_trade is not None:
        s.__dict__["risk_per_trade_pct"] = args.risk_per_trade
    if args.max_notional is not None:
        s.__dict__["max_notional_usd"] = args.max_notional
    if args.confidence is not None:
        s.__dict__["min_confidence"] = args.confidence
    if args.atr_stop is not None:
        s.__dict__["atr_stop_mult"] = args.atr_stop
    if args.rr is not None:
        s.__dict__["rr_ratio"] = args.rr
    if args.min_volume_zscore is not None:
        s.__dict__["min_volume_zscore"] = args.min_volume_zscore
    s.__dict__["trend_filter"] = args.trend_filter
    s.__dict__["volume_gate"] = args.volume_gate

    if args.since:
        start = _parse_iso(args.since)
    else:
        start = now_ms() - args.days * 86_400_000
    end = _parse_iso(args.end) if args.end else now_ms()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    async def go():
        bt = Backtester(s, confirm=args.confirm)
        try:
            candles = await bt.fetch(start, end)
            log.info("Fetched %d candle %s %s", len(candles), args.symbol, args.interval)
            rep = await bt.run(candles)
            out = rep.to_dict()
            if args.as_json:
                import json as _j
                print(_j.dumps(out, indent=2))
            else:
                log.info("Selesai. %d candle, %d sinyal (raw), %d terpilih, %d order, %d TP, %d SL",
                         rep.n_candles, rep.n_signals_raw, rep.n_signals_selected,
                         rep.n_filled, rep.n_tp, rep.n_sl)
                log.info("PnL real (paper): %.2f USDT | winrate %.1f%% | max DD %.2f | avg W %.2f / L %.2f",
                         rep.realized_pnl, rep.winrate * 100, rep.max_drawdown,
                         rep.avg_win, rep.avg_loss)
            await bt.close()
            return rep
        finally:
            await bt.close()

    asyncio.run(go())


if __name__ == "__main__":
    cli()
