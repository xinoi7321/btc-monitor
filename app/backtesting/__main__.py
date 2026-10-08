"""CLI:  python -m app.backtesting fetch ...   |   python -m app.backtesting run ...

`run` membaca candle dari SQLite aplikasi dan TIDAK memakai jaringan. `fetch` (opsional) mengisi
SQLite dari REST Binance publik memakai BinanceRest yang sama dengan aplikasi (tanpa kredensial).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from ..config import Settings
from ..models import INTERVAL_MS, now_ms
from ..storage.sqlite_store import SqliteStore
from .data import BacktestDataError
from .runner import DEFAULT_TUNED_WINDOWS, BacktestConfig, parse_iso, run_backtest


def _fmt(v, pct=False, money=False):
    if v is None:
        return "-"
    if pct:
        return f"{v:.2f}%"
    return f"{v:.2f}" if money else (f"{v:.3f}" if isinstance(v, float) else str(v))


def print_summary(out: dict) -> None:
    d = out["data"]
    print(f"\nRun {out['run_id']}  | strategi v{out['reproducibility']['strategy_version']}  "
          f"| config {out['reproducibility']['config_hash'][:8]}")
    print(f"Data {d['symbol']} {d['interval']}: {d['range_utc'][0]} .. {d['range_utc'][1]} "
          f"(split {d['split_open_time_utc']}; {d['split_rule']})")
    for period in ("dev", "test"):
        info = d[period]
        print(f"\n== {period.upper()}  {info['range_utc'][0]} .. {info['range_utc'][1]}  ({info['candles']} candle)"
              + ("   <-- HASIL UTAMA, jangan dipakai untuk memilih parameter" if period == "test" else ""))
        print(f"{'strategi':22}{'net%':>9}{'trade':>7}{'win%':>7}{'PF':>7}{'maxDD%':>8}{'fee':>9}{'slip':>9}{'expo%':>8}")
        for name, m in out["results"][period].items():
            print(f"{name:22}{_fmt(m['net_return_pct']):>9}{m['n_trades']:>7}"
                  f"{_fmt(None if m['win_rate'] is None else m['win_rate'] * 100):>7}{_fmt(m['profit_factor']):>7}"
                  f"{_fmt(m['max_drawdown_pct']):>8}{_fmt(m['fees_total'], money=True):>9}"
                  f"{_fmt(m['slippage_total'], money=True):>9}{_fmt(m['avg_exposure_pct']):>8}")
    t = out["results"]["test"]["pattern"]
    print(f"\nSinyal strategi pola (test): {t['signals']}")
    c = out["comparison_test"]
    print(f"Pola mengalahkan (net return, test): {c['pattern_beats_on_net_return']}")
    print(f"CI95 expectancy/trade: {t['expectancy_ci95']} | mengecualikan nol: {c['pattern_expectancy_ci95_excludes_zero']}")
    for w in out["warnings"]:
        print(f"  ! {w}")
    if "output_dir" in out:
        print(f"\nHasil lengkap: {out['output_dir']}/results.json (+ CSV trades/equity/signals)")


def _cmd_fetch(a: argparse.Namespace) -> int:
    from ..ingestion.binance_rest import BinanceRest
    s = Settings.from_env()
    store = SqliteStore(a.db or s.db_path)
    step = INTERVAL_MS[a.interval]
    end = (now_ms() // step) * step
    start = ((now_ms() - a.days * 86_400_000) // step) * step

    async def go() -> int:
        rest = BinanceRest(a.rest_base or s.rest_base)
        try:
            candles = await rest.backfill(a.symbol, a.interval, start, end)
        finally:
            await rest.close()
        store.upsert_candles(candles)
        return len(candles)

    n = asyncio.run(go())
    print(f"Tersimpan {n} candle {a.symbol} {a.interval} ke {a.db or s.db_path}")
    return 0


def _cmd_run(a: argparse.Namespace) -> int:
    s = Settings.from_env()
    store = SqliteStore(a.db or s.db_path)
    interval = a.interval or s.intervals[0]
    tuned = [(parse_iso(x), parse_iso(y), l) for x, y, l in DEFAULT_TUNED_WINDOWS]
    for w in a.tuned_window or []:
        if w.count(",") != 1:
            raise SystemExit("--tuned-window: gunakan format START_ISO,END_ISO")
        x, y = w.split(",")
        tuned.append((parse_iso(x), parse_iso(y), "--tuned-window"))
    cfg = BacktestConfig(
        symbol=(a.symbol or s.symbol).upper(), interval=interval,
        start_ms=parse_iso(a.start) if a.start else None, end_ms=parse_iso(a.end) if a.end else None,
        equity=a.equity, dev_frac=a.dev_frac, split_ms=parse_iso(a.split_date) if a.split_date else None,
        fee_bps=a.fee_bps, slippage_bps=a.slippage_bps, fill_model=a.fill_model, warmup_bars=a.warmup,
        baseline_sma=a.baseline_sma, max_gap_fraction=a.max_gap_fraction, allow_gaps=a.allow_gaps,
        kill_resume=a.kill_resume, tuned_windows=tuned)
    try:
        out = asyncio.run(run_backtest(s, cfg, store, Path(a.out_dir), argv=sys.argv[1:]))
    except BacktestDataError as e:
        print(f"GAGAL: {e}", file=sys.stderr)
        return 2
    print_summary(out)
    return 0


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    p = argparse.ArgumentParser(prog="python -m app.backtesting", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="isi SQLite dari REST Binance publik (satu-satunya perintah yang memakai jaringan)")
    f.add_argument("--symbol", default="BTCUSDT")
    f.add_argument("--interval", default="15m")
    f.add_argument("--days", type=int, default=365)
    f.add_argument("--db", default=None)
    f.add_argument("--rest-base", default=None)
    f.set_defaults(fn=_cmd_fetch)

    r = sub.add_parser("run", help="jalankan backtest dari SQLite (tanpa jaringan)")
    r.add_argument("--db", default=None, help="default: DB_PATH dari konfigurasi")
    r.add_argument("--symbol", default=None)
    r.add_argument("--interval", default=None, help="default: interval pertama di INTERVALS")
    r.add_argument("--start", default=None, help="ISO 8601 UTC, inklusif")
    r.add_argument("--end", default=None, help="ISO 8601 UTC, eksklusif")
    r.add_argument("--equity", type=float, default=1000.0, help="modal awal (USD)")
    r.add_argument("--dev-frac", type=float, default=0.6, help="porsi awal (urut waktu) untuk periode pengembangan")
    r.add_argument("--split-date", default=None, help="ISO; menggantikan --dev-frac")
    r.add_argument("--fee-bps", type=float, default=None, help="default: PAPER_FEE_BPS")
    r.add_argument("--slippage-bps", type=float, default=None, help="default: PAPER_SLIPPAGE_BPS")
    r.add_argument("--fill-model", choices=["next_open", "signal_close"], default="next_open")
    r.add_argument("--warmup", type=int, default=100, help="candle riwayat sebelum periode uji (tanpa trading)")
    r.add_argument("--baseline-sma", type=int, default=50, help="panjang SMA baseline momentum (tetap, jangan dituning)")
    r.add_argument("--max-gap-fraction", type=float, default=0.005)
    r.add_argument("--allow-gaps", action="store_true")
    r.add_argument("--kill-resume", choices=["next_day", "never"], default="next_day")
    r.add_argument("--tuned-window", action="append", metavar="START,END",
                   help="jendela yang sudah dipakai memilih konfigurasi (boleh berulang)")
    r.add_argument("--out-dir", default="backtest_results")
    r.set_defaults(fn=_cmd_run)

    a = p.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
