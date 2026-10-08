"""CLI untuk training model ML.

Usage:
    python -m app.ml.train --symbol BTCUSDT --horizon 15m --db data/btc.db
    python -m app.ml.train --symbol BTCUSDT --all-horizons --db data/btc.db
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from ..config import Settings
from ..storage.sqlite_store import SqliteStore
from .pipeline import train_all_horizons, TrainConfig, DEFAULT_TRAIN_CONFIG


def _setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


async def _cmd_train(args: argparse.Namespace) -> int:
    s = Settings.from_env()
    store = SqliteStore(args.db or s.db_path)
    model_dir = Path(args.model_dir)

    # Override config from CLI
    config = TrainConfig(
        model_type=args.model_type,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        calibration_method=args.calibration,
        model_config=DEFAULT_TRAIN_CONFIG.model_config,
    )

    if args.horizon:
        # Single horizon
        from .pipeline import train_horizon
        try:
            result = await train_horizon(args.symbol, args.horizon, store, model_dir, config)
            print(json.dumps(result, indent=2, default=str))
            return 0 if result["status"] == "success" else 1
        except Exception as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
    else:
        # All horizons
        results = await train_all_horizons(args.symbol, store, model_dir, config)
        print(json.dumps(results, indent=2, default=str))
        failed = [h for h, r in results.items() if r.get("status") != "success"]
        return 1 if failed else 0


async def _cmd_predict(args: argparse.Namespace) -> int:
    """Test prediction on latest data."""
    from .inference import MLInference
    from .targets import DEFAULT_TARGET_CONFIG

    s = Settings.from_env()
    store = SqliteStore(args.db or s.db_path)
    model_dir = Path(args.model_dir)

    inference = MLInference(model_dir, DEFAULT_TARGET_CONFIG)
    if not inference.load():
        print("No models loaded", file=sys.stderr)
        return 1

    for horizon in ("5m", "15m", "1h", "4h"):
        candles = store.get_candles(args.symbol, horizon, limit=500)
        if not candles:
            print(f"{horizon}: no data")
            continue
        result = inference.predict(candles, horizon, args.symbol)
        p_long = result.prob_long_calibrated
        p_short = result.prob_short_calibrated
        p_long_str = f"{p_long:.3f}" if p_long is not None else "N/A"
        p_short_str = f"{p_short:.3f}" if p_short is not None else "N/A"
        conf_str = f"{result.confidence:.3f}" if result.confidence is not None else "N/A"
        print(f"{horizon}: dir={result.direction} "
              f"p_long={p_long_str} "
              f"p_short={p_short_str} "
              f"conf={conf_str} "
              f"status={result.model_status}")
        if result.skipped_reason:
            print(f"  skipped: {result.skipped_reason}")

    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="python -m app.ml.train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    sub = p.add_subparsers(dest="cmd", required=True)

    # Train command
    tr = sub.add_parser("train", help="Train ML models")
    tr.add_argument("--symbol", default="BTCUSDT", help="Symbol to train (default: BTCUSDT)")
    tr.add_argument("--horizon", choices=["5m", "15m", "1h", "4h"], help="Single horizon (default: all)")
    tr.add_argument("--db", default=None, help="SQLite DB path (default: from config)")
    tr.add_argument("--model-dir", default="models", help="Model output directory (default: models/)")
    tr.add_argument("--model-type", choices=["lightgbm", "logistic"], default="lightgbm")
    tr.add_argument("--train-frac", type=float, default=0.6)
    tr.add_argument("--val-frac", type=float, default=0.2)
    tr.add_argument("--test-frac", type=float, default=0.2)
    tr.add_argument("--calibration", choices=["platt", "isotonic"], default="platt")
    tr.set_defaults(fn=_cmd_train)

    # Predict command (test inference)
    pr = sub.add_parser("predict", help="Test prediction on latest data")
    pr.add_argument("--symbol", default="BTCUSDT")
    pr.add_argument("--db", default=None)
    pr.add_argument("--model-dir", default="models")
    pr.set_defaults(fn=_cmd_predict)

    args = p.parse_args()
    _setup_logging(args.verbose)
    return asyncio.run(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())