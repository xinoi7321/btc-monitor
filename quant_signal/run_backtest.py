"""Jalankan pipeline offline: label -> fitur -> walk-forward -> kalibrasi -> gerbang 75% -> vonis.

Contoh:
    python run_backtest.py --synthetic                 # random walk, harus TIDAK ada edge
    python run_backtest.py --synthetic --edge 0.6      # ada edge buatan, pipeline harus menemukannya
    python run_backtest.py --symbol BTCUSDT --interval 15m --days 365 --cache btc_15m.csv
    python run_backtest.py --csv data_saya.csv
"""
from __future__ import annotations

import argparse

from data import check_integrity, fetch_klines, load_csv, synthetic_ohlcv
from features import build_features
from labeling import BarrierConfig, label_triple_barrier
from report import print_report
from walkforward import WFConfig, walk_forward_predict


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--synthetic", action="store_true")
    src.add_argument("--csv")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--interval", default="15m")
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--cache")
    ap.add_argument("--edge", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--k-tp", type=float, default=1.0)
    ap.add_argument("--k-sl", type=float, default=1.5)
    ap.add_argument("--fee-bps", type=float, default=5.0)
    ap.add_argument("--slip-bps", type=float, default=2.0)
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--min-signals", type=int, default=100)
    ap.add_argument("--splits", type=int, default=6)
    ap.add_argument("--out", help="simpan prediksi OOS ke CSV")
    a = ap.parse_args()

    if a.synthetic:
        df = synthetic_ohlcv(n=a.n, edge=a.edge, interval=a.interval)
    elif a.csv:
        df = load_csv(a.csv)
    else:
        df = fetch_klines(a.symbol, a.interval, a.days, a.cache)

    print(f"Data: {len(df):,} candle, {df.index[0]} -> {df.index[-1]}")
    for issue in check_integrity(df, a.interval) if not a.synthetic else []:
        print(f"  PERINGATAN data: {issue}")

    cfg = BarrierConfig(
        horizon=a.horizon, k_tp=a.k_tp, k_sl=a.k_sl, fee_bps=a.fee_bps, slippage_bps=a.slip_bps
    )
    lab = label_triple_barrier(df, cfg)
    X = build_features(df)
    print(
        f"Label: base rate TP-duluan LONG={lab['long_label'].mean():.3f}  "
        f"SHORT={lab['short_label'].mean():.3f}  (biaya round-trip {cfg.cost_frac * 100:.3f}%)"
    )

    preds = walk_forward_predict(X, lab, WFConfig(n_splits=a.splits))
    print(f"OOS: {len(preds):,} candle uji")
    print_report(preds, lab, cfg, WFConfig().models, a.threshold, a.min_signals)

    if a.out:
        preds.to_csv(a.out)
        print(f"Prediksi OOS disimpan: {a.out}")


if __name__ == "__main__":
    main()
