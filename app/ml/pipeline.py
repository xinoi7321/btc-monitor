"""ML Pipeline: training, evaluation, model management.

Orkestrasi end-to-end: load data -> feature engineering -> target definition ->
chronological split -> train -> calibrate -> evaluate -> save.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .features import build_feature_matrix, get_feature_names, DEFAULT_FEATURE_CONFIG
from .targets import compute_targets, compute_three_class_targets, DEFAULT_TARGET_CONFIG
from .models import (
    create_model, ModelBundle, ModelConfig, DEFAULT_MODEL_CONFIG, BaseModel,
    LightGBMModel, LogisticRegressionModel
)
from .calibration import calibrate_model, save_calibrator
from .inference import MLInference
from ..storage.sqlite_store import SqliteStore
from ..models import Candle, INTERVAL_MS

log = logging.getLogger("ml.pipeline")


@dataclass
class TrainConfig:
    """Konfigurasi training."""
    model_type: str = "lightgbm"  # "lightgbm" | "logistic"
    # Chronological splits: train/val/test
    train_frac: float = 0.6
    val_frac: float = 0.2
    test_frac: float = 0.2
    # Minimum samples per split (diturunkan untuk data terbatas BNB/SOL)
    min_train_samples: int = 150
    min_val_samples: int = 50
    min_test_samples: int = 50
    # Calibration
    calibration_method: str = "platt"  # "platt" | "isotonic"
    # Feature config
    feature_config: Any = DEFAULT_FEATURE_CONFIG
    # Target config
    target_config: Any = DEFAULT_TARGET_CONFIG
    # Model config
    model_config: ModelConfig = DEFAULT_MODEL_CONFIG


DEFAULT_TRAIN_CONFIG = TrainConfig()


def chronological_split(n: int, train_frac: float, val_frac: float) -> tuple[slice, slice, slice]:
    """Split indices secara kronologis (train -> val -> test)."""
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return slice(0, train_end), slice(train_end, val_end), slice(val_end, n)


async def prepare_training_data(store: SqliteStore, symbol: str, horizon: str,
                                 config: TrainConfig = DEFAULT_TRAIN_CONFIG) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Siapkan data training dari SQLite.

    Returns:
        X, y_long, y_short, feature_names
    """
    step = INTERVAL_MS[horizon]
    # Ambil semua candle yang ada
    candles = store.get_candles(symbol, horizon, limit=50000)

    if len(candles) < 400:
        raise ValueError(f"Data candle terlalu sedikit: {len(candles)} (min 400)")

    # Build features untuk setiap candle yang bisa dievaluasi
    h_candles = config.target_config.horizon_candles.get(horizon, 12)
    max_idx = len(candles) - h_candles

    if max_idx < config.min_train_samples + config.min_val_samples + config.min_test_samples:
        raise ValueError(f"Data tidak cukup untuk split: {max_idx} samples available")

    # Build feature matrix - gunakan fixed lookback window untuk setiap sample
    LOOKBACK = 220  # diperlukan minimal 210 untuk vol_regime_windows=200
    
    candle_windows = []
    for i in range(LOOKBACK, max_idx):
        # Gunakan candle[i-LOOKBACK:i+1] sebagai history untuk prediksi di i
        candle_windows.append(candles[i-LOOKBACK:i+1])

    log.info(f"Building features for {len(candle_windows)} samples...")
    X = build_feature_matrix(candle_windows, config.feature_config)

    # Compute targets
    y_long, y_short = compute_targets(candles, horizon, config.target_config)
    y_long = y_long[LOOKBACK:max_idx]
    y_short = y_short[LOOKBACK:max_idx]

    feature_names = get_feature_names(config.feature_config)

    log.info(f"Data ready: X={X.shape}, y_long={y_long.sum()}/{len(y_long)}, y_short={y_short.sum()}/{len(y_short)}")
    return X, y_long, y_short, feature_names


async def train_horizon(symbol: str, horizon: str, store: SqliteStore,
                         model_dir: Path, config: TrainConfig = DEFAULT_TRAIN_CONFIG) -> dict[str, Any]:
    """Train model untuk satu horizon."""
    from ..ml.targets import TargetConfig

    log.info(f"=== Training {symbol} {horizon} ===")

    # Prepare data
    X, y_long, y_short, feature_names = await prepare_training_data(store, symbol, horizon, config)

    # Chronological split
    n = len(X)
    train_idx, val_idx, test_idx = chronological_split(n, config.train_frac, config.val_frac)

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_long_train, y_long_val, y_long_test = y_long[train_idx], y_long[val_idx], y_long[test_idx]
    y_short_train, y_short_val, y_short_test = y_short[train_idx], y_short[val_idx], y_short[test_idx]

    log.info(f"Split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # Check class balance
    for name, y_train, y_val in [("LONG", y_long_train, y_long_val), ("SHORT", y_short_train, y_short_val)]:
        pos_train = y_train.sum()
        pos_val = y_val.sum()
        log.info(f"  {name}: train pos={pos_train}/{len(y_train)} ({pos_train/len(y_train):.2%}), "
                 f"val pos={pos_val}/{len(y_val)} ({pos_val/len(y_val):.2%})")
        if pos_train < 10:
            log.warning(f"  {name}: terlalu sedikit positive samples di train ({pos_train})")

    # Create models
    model_long = create_model(config.model_type, config.model_config)
    model_short = create_model(config.model_type, config.model_config)

    # Train
    log.info(f"Training {config.model_type} models...")
    model_long.fit(X_train, y_long_train, feature_names, X_val, y_long_val)
    model_short.fit(X_train, y_short_train, feature_names, X_val, y_short_val)

    # Predict on validation for calibration
    p_long_val = model_long.predict_proba(X_val)
    p_short_val = model_short.predict_proba(X_val)

    # Calibrate
    log.info("Calibrating...")
    cal_long, cal_res_long = calibrate_model(
        model_long.predict_proba(X_train), y_long_train,
        p_long_val, y_long_val,
        method=config.calibration_method
    )
    cal_short, cal_res_short = calibrate_model(
        model_short.predict_proba(X_train), y_short_train,
        p_short_val, y_short_val,
        method=config.calibration_method
    )

    # Evaluate on test set (FINAL, tidak dipakai untuk memilih model)
    p_long_test = model_long.predict_proba(X_test)
    p_short_test = model_short.predict_proba(X_test)

    p_long_test_cal = cal_long.transform(p_long_test)
    p_short_test_cal = cal_short.transform(p_short_test)

    # Test metrics
    from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
    test_metrics = {}
    for name, y_test, p_test, p_test_cal in [
        ("LONG", y_long_test, p_long_test, p_long_test_cal),
        ("SHORT", y_short_test, p_short_test, p_short_test_cal),
    ]:
        test_metrics[name] = {
            "log_loss_raw": float(log_loss(y_test, p_test)),
            "log_loss_calibrated": float(log_loss(y_test, p_test_cal)),
            "brier_raw": float(brier_score_loss(y_test, p_test)),
            "brier_calibrated": float(brier_score_loss(y_test, p_test_cal)),
            "roc_auc_raw": float(roc_auc_score(y_test, p_test)) if len(set(y_test)) > 1 else None,
            "roc_auc_calibrated": float(roc_auc_score(y_test, p_test_cal)) if len(set(y_test)) > 1 else None,
            "n_test": len(y_test),
            "pos_rate_test": float(y_test.mean()),
        }

    # Create bundle
    bundle = ModelBundle(
        horizon=horizon,
        model_long=model_long,
        model_short=model_short,
        feature_names=feature_names,
        target_config=config.target_config,
        model_config=config.model_config,
        metadata={
            "symbol": symbol,
            "trained_at": time.time(),
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "test_samples": len(X_test),
            "calibration_method": config.calibration_method,
            "calibration_long": cal_res_long.__dict__,
            "calibration_short": cal_res_short.__dict__,
            "test_metrics": test_metrics,
        }
    )

    # Save to per-symbol directory: model_dir/symbol/horizon/
    horizon_dir = model_dir / symbol / horizon
    horizon_dir.mkdir(parents=True, exist_ok=True)
    bundle.save(horizon_dir)
    save_calibrator(cal_long, horizon_dir / "calibrator_long.pkl")
    save_calibrator(cal_short, horizon_dir / "calibrator_short.pkl")

    log.info(f"Model saved to {horizon_dir}")
    return {
        "horizon": horizon,
        "status": "success",
        "test_metrics": test_metrics,
        "calibration_long": cal_res_long.__dict__,
        "calibration_short": cal_res_short.__dict__,
    }


async def train_all_horizons(symbol: str, store: SqliteStore, model_dir: Path,
                              config: TrainConfig = DEFAULT_TRAIN_CONFIG) -> dict[str, Any]:
    """Train model untuk semua horizon."""
    results = {}
    for horizon in ("5m", "15m", "1h", "4h"):
        try:
            res = await train_horizon(symbol, horizon, store, model_dir, config)
            results[horizon] = res
        except Exception as e:
            log.error(f"Training {horizon} gagal: {e}")
            results[horizon] = {"horizon": horizon, "status": "failed", "error": str(e)}
    return results


async def run_backtest_ml(store: SqliteStore, symbol: str, horizon: str,
                           model_dir: Path, config: TrainConfig = DEFAULT_TRAIN_CONFIG) -> dict[str, Any]:
    """Jalankan backtest dengan model ML (mirip backtesting runner tapi pakai ML predictions)."""
    # Load model
    inference = MLInference(model_dir, config.target_config)
    if not inference.load():
        return {"status": "failed", "error": "Model tidak ditemukan"}

    # Get candles
    candles = store.get_candles(symbol, horizon, limit=50000)
    h_candles = config.target_config.horizon_candles.get(horizon, 12)

    # Simulate predictions candle by candle
    predictions = []
    for i in range(h_candles + 200, len(candles) - h_candles):
        hist = candles[:i+1]
        result = inference.predict(hist, horizon, symbol)
        if result.direction != "NO_SIGNAL":
            predictions.append({
                "idx": i,
                "time": candles[i].close_time,
                "direction": result.direction,
                "prob_long": result.prob_long_calibrated,
                "prob_short": result.prob_short_calibrated,
                "confidence": result.confidence,
            })

    # Evaluate predictions against actual outcomes
    # (simplified - full backtest would use the backtesting venue)
    return {
        "status": "completed",
        "n_predictions": len(predictions),
        "predictions": predictions[:100],  # sample
    }


# ============================================================================
# Walk-Forward Evaluation Framework
# ============================================================================

@dataclass
class WalkForwardConfig:
    """Konfigurasi walk-forward evaluation."""
    # Window sizes (dalam jumlah candle)
    train_window: int = 2000
    test_window: int = 500
    step: int = 500  # geser window per step
    # Minimum samples
    min_train_samples: int = 500
    min_test_samples: int = 100
    # Models to evaluate
    model_types: list[str] = field(default_factory=lambda: ["lightgbm", "logistic", "majority_class", "random_walk"])
    # Retrain frequency (setiap berapa step retrain)
    retrain_every: int = 1


@dataclass
class WalkForwardResult:
    """Hasil evaluasi walk-forward untuk satu fold."""
    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    model_type: str
    horizon: str
    symbol: str
    metrics: dict[str, float]
    n_train: int
    n_test: int
    predictions: list[dict]


async def walk_forward_evaluate(store: SqliteStore, symbol: str, horizon: str,
                                 config: WalkForwardConfig,
                                 train_config: TrainConfig = DEFAULT_TRAIN_CONFIG,
                                 model_dir: Path | None = None) -> list[WalkForwardResult]:
    """Walk-forward evaluation: train pada window, test pada window berikutnya, geser, ulangi.
    
    Ini mencegah data leakage dan memberikan estimasi performa yang lebih realistis
    dibanding single train/val/test split.
    
    Args:
        store: SqliteStore dengan data historis
        symbol: Simbol trading
        horizon: Timeframe
        config: WalkForwardConfig
        train_config: TrainConfig untuk training params
        model_dir: Directory untuk simpan model (optional)
    
    Returns:
        List WalkForwardResult per fold
    """
    from ..ml.targets import compute_targets
    from ..ml.features import build_feature_matrix, DEFAULT_FEATURE_CONFIG
    from ..models import Candle, INTERVAL_MS
    
    candles = store.get_candles(symbol, horizon, limit=50000)
    if len(candles) < config.train_window + config.test_window:
        raise ValueError(f"Data tidak cukup untuk walk-forward: {len(candles)} candles")
    
    h_candles = train_config.target_config.horizon_candles.get(horizon, 12)
    max_idx = len(candles) - h_candles
    
    # Build feature matrix dan targets untuk semua data
    LOOKBACK = 220
    candle_windows = []
    for i in range(LOOKBACK, max_idx):
        candle_windows.append(candles[i-LOOKBACK:i+1])
    
    log.info(f"Building features for {len(candle_windows)} samples...")
    X_all = build_feature_matrix(candle_windows, train_config.feature_config)
    
    y_long_all, y_short_all = compute_targets(candles, horizon, train_config.target_config)
    y_long_all = y_long_all[LOOKBACK:max_idx]
    y_short_all = y_short_all[LOOKBACK:max_idx]
    
    feature_names = get_feature_names(train_config.feature_config)
    
    results = []
    fold = 0
    
    # Walk-forward loop
    for start_idx in range(0, len(X_all) - config.train_window - config.test_window + 1, config.step):
        train_end = start_idx + config.train_window
        test_end = min(train_end + config.test_window, len(X_all))
        
        if test_end - train_end < config.min_test_samples:
            break
        if train_end - start_idx < config.min_train_samples:
            continue
        
        X_train = X_all[start_idx:train_end]
        X_test = X_all[train_end:test_end]
        
        for model_type in config.model_types:
            # Train LONG model
            train_cfg = replace(train_config, model_type=model_type)
            model_long = create_model(model_type, train_cfg.model_config)
            model_short = create_model(model_type, train_cfg.model_config)
            
            # Train
            y_long_train = y_long_all[start_idx:train_end]
            y_short_train = y_short_all[start_idx:train_end]
            
            model_long.fit(X_train, y_long_train, feature_names)
            model_short.fit(X_train, y_short_train, feature_names)
            
            # Predict on test
            p_long_test = model_long.predict_proba(X_test)
            p_short_test = model_short.predict_proba(X_test)
            
            # Compute metrics
            from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, accuracy_score
            
            y_long_test = y_long_all[train_end:test_end]
            y_short_test = y_short_all[train_end:test_end]
            
            metrics = {}
            for name, y_test, p_test in [
                ("LONG", y_long_test, p_long_test),
                ("SHORT", y_short_test, p_short_test),
            ]:
                if len(set(y_test)) > 1:
                    metrics[f"{name}_log_loss"] = float(log_loss(y_test, p_test))
                    metrics[f"{name}_brier"] = float(brier_score_loss(y_test, p_test))
                    metrics[f"{name}_roc_auc"] = float(roc_auc_score(y_test, p_test))
                    # Direction accuracy at 0.5 threshold
                    pred_dir = (p_test > 0.5).astype(int)
                    metrics[f"{name}_accuracy"] = float(accuracy_score(y_test, pred_dir))
                else:
                    # Only one class: log_loss needs labels parameter
                    metrics[f"{name}_log_loss"] = float(log_loss(y_test, p_test, labels=[0, 1]))
                    metrics[f"{name}_brier"] = float(brier_score_loss(y_test, p_test))
                    metrics[f"{name}_roc_auc"] = None
                    metrics[f"{name}_accuracy"] = None
            
            # Coverage: porsi test samples dengan signal (prob > threshold atau < 1-threshold)
            threshold = 0.55
            long_signal = (p_long_test > threshold) | (p_long_test < 1 - threshold)
            short_signal = (p_short_test > threshold) | (p_short_test < 1 - threshold)
            metrics["coverage"] = float((long_signal | short_signal).mean())
            
            # Save predictions sample
            predictions = []
            for i in range(min(10, len(X_test))):
                predictions.append({
                    "idx": train_end + i,
                    "prob_long": float(p_long_test[i]),
                    "prob_short": float(p_short_test[i]),
                    "true_long": int(y_long_test[i]),
                    "true_short": int(y_short_test[i]),
                })
            
            result = WalkForwardResult(
                fold=fold,
                train_start=start_idx,
                train_end=train_end,
                test_start=train_end,
                test_end=test_end,
                model_type=model_type,
                horizon=horizon,
                symbol=symbol,
                metrics=metrics,
                n_train=len(X_train),
                n_test=len(X_test),
                predictions=predictions,
            )
            results.append(result)
            
            log.info(f"Fold {fold} {model_type} {horizon}: "
                     f"LONG LL={metrics.get('LONG_log_loss', 'N/A'):.4f}, "
                     f"SHORT LL={metrics.get('SHORT_log_loss', 'N/A'):.4f}, "
                     f"Coverage={metrics['coverage']:.2%}")
        
        fold += 1
    
    return results


async def compare_models_walkforward(store: SqliteStore, symbol: str, horizons: list[str],
                                      config: WalkForwardConfig,
                                      train_config: TrainConfig = DEFAULT_TRAIN_CONFIG) -> dict[str, Any]:
    """Bandingkan multiple models menggunakan walk-forward evaluation.
    
    Returns ringkasan performa per model per horizon.
    """
    all_results = {}
    
    for horizon in horizons:
        log.info(f"=== Walk-forward evaluation for {symbol} {horizon} ===")
        results = await walk_forward_evaluate(store, symbol, horizon, config, train_config)
        
        # Aggregate metrics per model_type
        model_perf = {}
        for r in results:
            if r.model_type not in model_perf:
                model_perf[r.model_type] = {
                    "LONG_log_loss": [],
                    "SHORT_log_loss": [],
                    "LONG_brier": [],
                    "SHORT_brier": [],
                    "LONG_roc_auc": [],
                    "SHORT_roc_auc": [],
                    "coverage": [],
                    "n_folds": 0,
                }
            perf = model_perf[r.model_type]
            perf["LONG_log_loss"].append(r.metrics.get("LONG_log_loss", 0))
            perf["SHORT_log_loss"].append(r.metrics.get("SHORT_log_loss", 0))
            perf["LONG_brier"].append(r.metrics.get("LONG_brier", 0))
            perf["SHORT_brier"].append(r.metrics.get("SHORT_brier", 0))
            if r.metrics.get("LONG_roc_auc") is not None:
                perf["LONG_roc_auc"].append(r.metrics["LONG_roc_auc"])
            if r.metrics.get("SHORT_roc_auc") is not None:
                perf["SHORT_roc_auc"].append(r.metrics["SHORT_roc_auc"])
            perf["coverage"].append(r.metrics["coverage"])
            perf["n_folds"] += 1
        
        # Average metrics
        for model_type, perf in model_perf.items():
            for key in perf:
                if isinstance(perf[key], list) and perf[key]:
                    perf[key] = float(np.mean(perf[key]))
        
        all_results[horizon] = {
            "model_performance": model_perf,
            "best_model": min(model_perf.keys(), 
                            key=lambda m: model_perf[m].get("LONG_log_loss", 999) + model_perf[m].get("SHORT_log_loss", 999))
        }
    
    return all_results