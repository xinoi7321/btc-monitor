"""Sweep 2nd-order: apakah next-bar confirmation (jangan beli di puncak pola) bikin edge
robust? Fetch 2 jendela, larikan konfigurasi x confirm di memori."""
import asyncio
import datetime as dt

from app.backtest import Backtester
from app.config import Settings
from app.ingestion.binance_rest import BinanceRest

WINDOWS = [
    ("2026-09-08", "2026-09-22", "HOLDOUT"),
    ("2026-09-22", "2026-10-06", "RECENT"),
]
BASE = dict(min_confidence=0.6, atr_stop_mult=1.5, rr_ratio=2.0,
            trend_filter=True, volume_gate=True, min_volume_zscore=0.5)
RICH = dict(min_confidence=0.7, atr_stop_mult=2.0, rr_ratio=3.0,
            trend_filter=True, volume_gate=True, min_volume_zscore=0.5)


def iso(s):
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return int(t.replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


def override(kv):
    s = Settings(symbol="BTCUSDT", intervals=("5m",),
                 rest_base="https://data-api.binance.vision", cooldown_sec=0)
    s.__dict__.update(kv)
    return s


async def main():
    rest = BinanceRest("https://data-api.binance.vision")
    data = {}
    for start, end, tag in WINDOWS:
        c = await rest.backfill("BTCUSDT", "5m", iso(start), iso(end))
        data[tag] = c
        print(f"[fetch] {tag}: {len(c)} candle 5m", flush=True)
    await rest.close()

    print(f"{'cfg':5} | {'conf':5} | {'win':6} | {'PnL':>8} | {'wr':>6} | {'W':>5} {'L':>5} | fll TP SL | dd", flush=True)
    print("-" * 82, flush=True)
    for name, kv in [("base", BASE), ("rich", RICH)]:
        for confirm in (False, True):
            for tag, c in data.items():
                s = override(kv)
                bt = Backtester(s, rest=BinanceRest("https://data-api.binance.vision"), confirm=confirm)
                await bt.rest.close()
                rep = await bt.run(c)
                print(f"{name:5} | {str(confirm):5} | {tag:6} | {rep.realized_pnl:>8.2f} | {rep.winrate:>6.1%} | "
                      f"{rep.avg_win:>5.2f} {rep.avg_loss:>5.2f} | {rep.n_filled:>3} {rep.n_tp:>2} {rep.n_sl:>2} | {rep.max_drawdown:.1f}",
                      flush=True)


if __name__ == "__main__":
    asyncio.run(main())
