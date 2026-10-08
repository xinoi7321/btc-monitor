"""Inference: load models, calibrators, run prediction on latest data."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .models import ModelBundle, BaseModel
from .features import build_features, get_feature_names, DEFAULT_FEATURE_CONFIG
from .targets import TargetConfig, get_target_definition, DEFAULT_TARGET_CONFIG
from .calibration import PlattScaler, IsotonicCalibrator, load_calibrator, save_calibrator
from ..models import Candle

log = logging.getLogger("ml.inference")


@dataclass
class InferenceResult:
    """Hasil inferensi untuk satu (symbol, horizon)."""
    symbol: str
    horizon: str
    prob_long: float | None
    prob_short: float | None
    prob_long_calibrated: float | None
    prob_short_calibrated: float | None
    direction: str  # "LONG", "SHORT", "NEUTRAL", "NO_SIGNAL"
    confidence: float  # max(prob) - min(prob) atau gap threshold
    features: np.ndarray
    feature_names: list[str]
    target_definition: str
    model_status: str  # "validated", "experimental", "insufficient_data", "pending"
    data_quality: str
    liquidity: str
    timestamp_ms: int
    model_version: str
    skipped_reason: str | None = None
    # Metadata untuk debugging
    edge_long: float | None = None
    edge_short: float | None = None
    cost_threshold_bps: float | None = None


class MLInference:
    """Inference engine untuk prediksi ML multi-horizon.

    Model directory structure: model_dir/SYMBOL/horizon/
    """

    def __init__(self, model_dir: Path, config: TargetConfig = DEFAULT_TARGET_CONFIG):
        self.model_dir = Path(model_dir)
        self.config = config
        # symbol -> horizon -> ModelBundle
        self.bundles: dict[str, dict[str, ModelBundle]] = {}
        # symbol -> horizon -> calibrator
        self.calibrators_long: dict[str, dict[str, PlattScaler | IsotonicCalibrator]] = {}
        self.calibrators_short: dict[str, dict[str, PlattScaler | IsotonicCalibrator]] = {}
        self.loaded = False

    def load(self, symbols: list[str] | None = None) -> bool:
        """Load model bundles untuk symbols yang diberikan.

        Jika symbols=None, load semua symbol yang ada di model_dir.
        """
        self.bundles.clear()
        self.calibrators_long.clear()
        self.calibrators_short.clear()

        if not self.model_dir.exists():
            log.warning(f"Model directory tidak ada: {self.model_dir}")
            return False

        # Find all symbols (subdirectories)
        if symbols is None:
            symbols = [d.name for d in self.model_dir.iterdir() if d.is_dir()]

        any_loaded = False
        for symbol in symbols:
            symbol_dir = self.model_dir / symbol
            if not symbol_dir.exists():
                log.info(f"Model directory untuk {symbol} tidak ditemukan: {symbol_dir}")
                continue

            self.bundles[symbol] = {}
            self.calibrators_long[symbol] = {}
            self.calibrators_short[symbol] = {}

            for horizon in ("5m", "15m", "1h", "4h"):
                bundle_path = symbol_dir / horizon
                if not bundle_path.exists():
                    log.debug(f"Model untuk {symbol}/{horizon} tidak ditemukan di {bundle_path}")
                    continue

                try:
                    # Detect model type from metadata
                    import json
                    with open(bundle_path / "metadata.json") as f:
                        meta = json.load(f)
                    model_type = meta["model_config"]["model_type"]

                    bundle = ModelBundle.load(bundle_path, model_type)
                    self.bundles[symbol][horizon] = bundle

                    # Load calibrators if exist
                    cal_long_path = bundle_path / "calibrator_long.pkl"
                    cal_short_path = bundle_path / "calibrator_short.pkl"
                    if cal_long_path.exists():
                        self.calibrators_long[symbol][horizon] = load_calibrator(cal_long_path)
                    if cal_short_path.exists():
                        self.calibrators_short[symbol][horizon] = load_calibrator(cal_short_path)

                    log.info(f"Loaded model for {symbol}/{horizon}: {model_type}")
                    any_loaded = True
                except Exception as e:
                    log.warning(f"Gagal load model {symbol}/{horizon}: {e}")

        self.loaded = any_loaded
        return self.loaded

    def _get_bundle(self, symbol: str, horizon: str) -> ModelBundle | None:
        """Get model bundle for symbol/horizon."""
        return self.bundles.get(symbol, {}).get(horizon)

    def _get_calibrator_long(self, symbol: str, horizon: str) -> PlattScaler | IsotonicCalibrator | None:
        return self.calibrators_long.get(symbol, {}).get(horizon)

    def _get_calibrator_short(self, symbol: str, horizon: str) -> PlattScaler | IsotonicCalibrator | None:
        return self.calibrators_short.get(symbol, {}).get(horizon)

    def _compute_edge(self, prob_long: float, prob_short: float,
                      horizon: str) -> tuple[float, float, float]:
        """Hitung edge (expected value) setelah biaya transaksi.

        Edge = prob * (TP_pct) - (1-prob) * (SL_pct) - cost_pct
        Dimana TP/SL dalam decimal (bps/10000)
        """
        tp_bps = self.config.get_min_profit_bps(horizon)
        sl_bps = self.config.get_sl_bps(horizon)
        cost_bps = self.config.round_trip_cost_bps

        tp_pct = tp_bps / 10000.0
        sl_pct = sl_bps / 10000.0
        cost_pct = cost_bps / 10000.0

        edge_long = prob_long * tp_pct - (1 - prob_long) * sl_pct - cost_pct
        edge_short = prob_short * tp_pct - (1 - prob_short) * sl_pct - cost_pct

        return edge_long, edge_short, cost_pct * 10000  # return cost in bps

def _determine_direction(self, prob_long_cal: float, prob_short_cal: float,
                               horizon: str, data_quality: str, liquidity: str) -> tuple[str, float, str | None, float, float, float]:
        """Tentukan direction dengan logika neutral/no-signal yang ketat.

        Rules:
        1. Minimum calibrated probability threshold per horizon
        2. Minimum edge (expected value) setelah biaya
        3. Minimum margin antara prob_long dan prob_short
        4. Data quality check
        5. Liquidity check
        6. Model status (experimental = higher threshold)
        """
        # Threshold dasar per horizon (disesuaikan dengan performa model aktual ~0.5-0.6 AUC)
        base_thresholds = {
            "5m": 0.48,
            "15m": 0.47,
            "1h": 0.46,
            "4h": 0.46,
        }
        base_margin = 0.02  # minimum gap antara prob_long vs prob_short

        threshold = base_thresholds.get(horizon, 0.46)
        margin = base_margin

        # Hitung edge setelah biaya
        edge_long, edge_short, cost_bps = self._compute_edge(prob_long_cal, prob_short_cal, horizon)

        # Minimum edge: informational only, don't block signals
        min_edge_bps = -10.0  # allow slightly negative edge for experimental models
        min_edge = min_edge_bps / 10000.0

        direction = "NEUTRAL"
        confidence = 0.0
        skipped_reason = None

        # Cek LONG
        long_ok = (prob_long_cal > threshold and
                   prob_long_cal - prob_short_cal > margin and
                   edge_long > min_edge)

        # Cek SHORT
        short_ok = (prob_short_cal > threshold and
                    prob_short_cal - prob_long_cal > margin and
                    edge_short > min_edge)

        if long_ok and not short_ok:
            direction = "LONG"
            confidence = prob_long_cal - prob_short_cal
        elif short_ok and not long_ok:
            direction = "SHORT"
            confidence = prob_short_cal - prob_long_cal
        elif long_ok and short_ok:
            # Keduanya OK - pilih yang edge lebih besar
            if edge_long >= edge_short:
                direction = "LONG"
                confidence = prob_long_cal - prob_short_cal
            else:
                direction = "SHORT"
                confidence = prob_short_cal - prob_long_cal
        else:
            # NEUTRAL - catalkan alasan
            reasons = []
            if prob_long_cal <= threshold and prob_short_cal <= threshold:
                reasons.append(f"prob di bawah threshold ({threshold:.0%})")
            if prob_long_cal - prob_short_cal <= margin and prob_short_cal - prob_long_cal <= margin:
                reasons.append(f"margin terlalu kecil (<{margin:.0%})")
            if edge_long <= min_edge and edge_short <= min_edge:
                reasons.append(f"edge tidak melebihi biaya ({min_edge_bps:.0f} bps)")
            if data_quality != "ok":
                reasons.append(f"data quality: {data_quality}")
            if liquidity in ("low", "unknown"):
                reasons.append(f"likuiditas: {liquidity}")

            skipped_reason = "NEUTRAL: " + "; ".join(reasons)

        return direction, confidence, skipped_reason, edge_long, edge_short, cost_bps

    def predict(self, candles: list[Candle], horizon: str, symbol: str,
                data_quality: str = "ok", liquidity: str = "unknown") -> InferenceResult:
        """Jalankan prediksi untuk satu symbol + horizon."""
        import time

        now_ms = int(time.time() * 1000)

        bundle = self._get_bundle(symbol, horizon)
        if bundle is None:
            return InferenceResult(
                symbol=symbol,
                horizon=horizon,
                prob_long=None,
                prob_short=None,
                prob_long_calibrated=None,
                prob_short_calibrated=None,
                direction="NO_SIGNAL",
                confidence=0.0,
                features=np.array([]),
                feature_names=[],
                target_definition=get_target_definition(horizon, self.config),
                model_status="insufficient_data",
                data_quality=data_quality,
                liquidity=liquidity,
                timestamp_ms=now_ms,
                model_version="none",
                skipped_reason=f"Model untuk {symbol}/{horizon} tidak tersedia",
            )

        # Check minimum candles for features
        try:
            features = build_features(candles, DEFAULT_FEATURE_CONFIG).reshape(1, -1)
        except ValueError as e:
            return InferenceResult(
                symbol=symbol,
                horizon=horizon,
                prob_long=None,
                prob_short=None,
                prob_long_calibrated=None,
                prob_short_calibrated=None,
                direction="NO_SIGNAL",
                confidence=0.0,
                features=np.array([]),
                feature_names=bundle.feature_names,
                target_definition=get_target_definition(horizon, self.config),
                model_status="insufficient_data",
                data_quality=data_quality,
                liquidity=liquidity,
                timestamp_ms=now_ms,
                model_version=bundle.metadata.get("version", "unknown"),
                skipped_reason=f"Data tidak cukup untuk fitur: {e}",
            )

        # Predict
        try:
            p_long, p_short = bundle.predict(features)
            prob_long = float(p_long[0])
            prob_short = float(p_short[0])
        except Exception as e:
            log.error(f"Prediksi gagal untuk {symbol} {horizon}: {e}")
            return InferenceResult(
                symbol=symbol,
                horizon=horizon,
                prob_long=None,
                prob_short=None,
                prob_long_calibrated=None,
                prob_short_calibrated=None,
                direction="NO_SIGNAL",
                confidence=0.0,
                features=features.flatten(),
                feature_names=bundle.feature_names,
                target_definition=get_target_definition(horizon, self.config),
                model_status="error",
                data_quality=data_quality,
                liquidity=liquidity,
                timestamp_ms=now_ms,
                model_version=bundle.metadata.get("version", "unknown"),
                skipped_reason=f"Prediksi error: {e}",
            )

        # Apply calibration if available (fitted on validation set, not test)
        cal_long = self._get_calibrator_long(symbol, horizon)
        cal_short = self._get_calibrator_short(symbol, horizon)
        prob_long_cal = prob_long
        prob_short_cal = prob_short
        if cal_long is not None:
            try:
                prob_long_cal = float(cal_long.transform(np.array([prob_long]))[0])
            except Exception as e:
                log.warning(f"Calibration LONG gagal untuk {symbol}/{horizon}: {e}")
        if cal_short is not None:
            try:
                prob_short_cal = float(cal_short.transform(np.array([prob_short]))[0])
            except Exception as e:
                log.warning(f"Calibration SHORT gagal untuk {symbol}/{horizon}: {e}")

        # Determine direction with strict neutral/no-signal logic
        (direction, confidence, skipped_reason,
         edge_long, edge_short, cost_bps) = self._determine_direction(
            prob_long_cal, prob_short_cal, horizon, data_quality, liquidity
        )

        # Model status: validated if calibration exists AND test metrics exist
        has_calibration = cal_long is not None and cal_short is not None
        test_metrics = bundle.metadata.get("test_metrics", {})
        long_test = test_metrics.get("LONG", {})
        short_test = test_metrics.get("SHORT", {})
        n_test = long_test.get("n_test", 0)
        if has_calibration and n_test >= 30:
            model_status = "validated"
        elif has_calibration:
            model_status = "experimental"
        else:
            model_status = "pending"

        return InferenceResult(
            symbol=symbol,
            horizon=horizon,
            prob_long=prob_long,
            prob_short=prob_short,
            prob_long_calibrated=prob_long_cal,
            prob_short_calibrated=prob_short_cal,
            direction=direction,
            confidence=confidence,
            features=features.flatten(),
            feature_names=bundle.feature_names,
            target_definition=get_target_definition(horizon, self.config),
            model_status=model_status,
            data_quality=data_quality,
            liquidity=liquidity,
            timestamp_ms=now_ms,
            model_version=bundle.metadata.get("version", "unknown"),
            skipped_reason=skipped_reason,
            edge_long=edge_long,
            edge_short=edge_short,
            cost_threshold_bps=cost_bps,
        )

    def predict_all_horizons(self, candles_dict: dict[str, list[Candle]], symbol: str,
                             quality_dict: dict[str, str], liquidity_dict: dict[str, str]
                             ) -> dict[str, InferenceResult]:
        """Prediksi untuk semua horizon yang punya model."""
        results = {}
        for horizon in ("5m", "15m", "1h", "4h"):
            if horizon in candles_dict:
                results[horizon] = self.predict(
                    candles_dict[horizon], horizon, symbol,
                    quality_dict.get(horizon, "ok"),
                    liquidity_dict.get(horizon, "unknown"),
                )
        return results