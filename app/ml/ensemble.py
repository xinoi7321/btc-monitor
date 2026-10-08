"""Ensemble model selection per horizon.

Pilih model terbaik per horizon berdasarkan walk-forward validation.
Tidak menggabungkan secara naif - evaluasi terpisah, pilih yang terbaik.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .models import create_model, ModelConfig, BaseModel, DEFAULT_MODEL_CONFIG
from .inference import MLInference, InferenceResult
from ..storage.sqlite_store import SqliteStore
from ..models import Candle

log = logging.getLogger("ml.ensemble")


@dataclass
class ModelWeight:
    """Bobot model dalam ensemble."""
    model_type: str
    weight: float
    horizon: str
    validation_score: float  # log_loss atau metrik lain


@dataclass
class EnsembleConfig:
    """Konfigurasi ensemble."""
    # Model types yang dievaluasi
    candidate_models: list[str] = field(default_factory=lambda: [
        "lightgbm", "logistic", "majority_class", "random_walk"
    ])
    # Metrik untuk memilih model terbaik
    selection_metric: str = "log_loss"  # "log_loss", "brier", "roc_auc"
    # Minimum improvement over baseline untuk pakai model kompleks
    min_improvement: float = 0.01
    # Weighting method: "best_only", "softmax", "uniform"
    weighting_method: str = "best_only"


class EnsembleSelector:
    """Pilih model terbaik per horizon berdasarkan validation performance."""
    
    def __init__(self, config: EnsembleConfig = EnsembleConfig()):
        self.config = config
        self.best_models: dict[str, str] = {}  # horizon -> model_type
        self.model_weights: dict[str, list[ModelWeight]] = {}  # horizon -> weights
        self.selection_history: list[dict] = []
    
    def select_best_model(self, walkforward_results: dict[str, Any]) -> dict[str, str]:
        """Pilih model terbaik per horizon dari hasil walk-forward.
        
        Args:
            walkforward_results: Output dari compare_models_walkforward
            
        Returns:
            Dict horizon -> best_model_type
        """
        best_models = {}
        
        for horizon, result in walkforward_results.items():
            model_perf = result.get("model_performance", {})
            if not model_perf:
                continue
            
            # Pilih berdasarkan selection_metric
            metric_key = f"LONG_{self.config.selection_metric}"
            if metric_key not in next(iter(model_perf.values())):
                metric_key = f"SHORT_{self.config.selection_metric}"
            
            # Cari model dengan metric terendah (untuk log_loss, brier) atau tertinggi (roc_auc)
            reverse = self.config.selection_metric == "roc_auc"
            
            valid_models = {
                m: perf for m, perf in model_perf.items()
                if perf.get(metric_key) is not None
            }
            
            if not valid_models:
                log.warning(f"Tidak ada model valid untuk {horizon}")
                continue
            
            # Pilih berdasarkan metric: min untuk log_loss/brier, max untuk roc_auc
            if self.config.selection_metric == "roc_auc":
                best_model = max(valid_models.keys(), 
                               key=lambda m: valid_models[m][metric_key])
            else:
                best_model = min(valid_models.keys(), 
                               key=lambda m: valid_models[m][metric_key])
            
            # Cek improvement over baseline (majority_class)
            baseline_metric = model_perf.get("majority_class", {}).get(metric_key)
            best_metric = valid_models[best_model][metric_key]
            
            if baseline_metric is not None:
                if self.config.selection_metric == "roc_auc":
                    improvement = best_metric - baseline_metric
                else:
                    improvement = baseline_metric - best_metric
                
                if improvement < self.config.min_improvement:
                    log.info(f"{horizon}: {best_model} improvement {improvement:.4f} < {self.config.min_improvement}, "
                             f"fallback ke majority_class")
                    best_model = "majority_class"
            
            best_models[horizon] = best_model
            log.info(f"{horizon}: Selected {best_model} ({self.config.selection_metric}={best_metric:.4f})")
        
        self.best_models = best_models
        return best_models
    
    def compute_weights(self, walkforward_results: dict[str, Any]) -> dict[str, list[ModelWeight]]:
        """Hitung bobot ensemble per horizon (softmax over negative log_loss)."""
        weights = {}
        
        for horizon, result in walkforward_results.items():
            model_perf = result.get("model_performance", {})
            if not model_perf:
                continue
            
            metric_key = f"LONG_{self.config.selection_metric}"
            if metric_key not in next(iter(model_perf.values())):
                metric_key = f"SHORT_{self.config.selection_metric}"
            
            model_scores = []
            for m, perf in model_perf.items():
                score = perf.get(metric_key)
                if score is not None:
                    model_scores.append((m, score))
            
            if not model_scores:
                continue
            
            # Softmax over negative score (lower log_loss = higher weight)
            scores = np.array([s for _, s in model_scores])
            if self.config.selection_metric in ("log_loss", "brier"):
                scores = -scores  # negate so lower is better
            
            # Temperature scaling
            temp = 1.0
            exp_scores = np.exp(scores / temp)
            softmax_weights = exp_scores / exp_scores.sum()
            
            horizon_weights = [
                ModelWeight(
                    model_type=m,
                    weight=float(w),
                    horizon=horizon,
                    validation_score=float(s)
                )
                for (m, s), w in zip(model_scores, softmax_weights)
            ]
            weights[horizon] = horizon_weights
        
        self.model_weights = weights
        return weights


class EnsembleInference:
    """Ensemble inference: gabungkan prediksi dari multiple models.
    
    Hanya gunakan models yang lolos selection (best_models per horizon).
    """
    
    def __init__(self, model_dir: Path, best_models: dict[str, str],
                 target_config: Any = None):
        self.model_dir = Path(model_dir)
        self.best_models = best_models
        self.target_config = target_config
        self.inferences: dict[str, MLInference] = {}
        
        # Load inference engine per horizon
        for horizon, model_type in best_models.items():
            horizon_dir = self.model_dir / horizon
            if horizon_dir.exists():
                inf = MLInference(horizon_dir, target_config)
                if inf.load():
                    self.inferences[horizon] = inf
                    log.info(f"Loaded ensemble model for {horizon}: {model_type}")
                else:
                    log.warning(f"Failed to load model for {horizon}: {model_type}")
    
    def predict(self, candles: list[Candle], horizon: str, symbol: str,
                data_quality: str = "ok", liquidity: str = "unknown") -> InferenceResult:
        """Prediksi menggunakan model terbaik untuk horizon ini."""
        if horizon not in self.inferences:
            # Return NO_SIGNAL jika model tidak ada
            import time
            from .targets import get_target_definition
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
                target_definition=get_target_definition(horizon, self.target_config),
                model_status="insufficient_data",
                data_quality=data_quality,
                liquidity=liquidity,
                timestamp_ms=int(time.time() * 1000),
                model_version="none",
                skipped_reason=f"Ensemble model untuk {horizon} tidak tersedia",
            )
        
        return self.inferences[horizon].predict(candles, horizon, symbol, data_quality, liquidity)
    
    def predict_all_horizons(self, candles_dict: dict[str, list[Candle]], symbol: str,
                              quality_dict: dict[str, str], liquidity_dict: dict[str, str]
                              ) -> dict[str, InferenceResult]:
        """Prediksi untuk semua horizon yang punya model."""
        results = {}
        for horizon, candles in candles_dict.items():
            if horizon in self.inferences:
                results[horizon] = self.predict(candles, horizon, symbol,
                                                quality_dict.get(horizon, "ok"),
                                                liquidity_dict.get(horizon, "unknown"))
        return results


def save_ensemble_config(best_models: dict[str, str], 
                         model_weights: dict[str, list[ModelWeight]],
                         path: Path) -> None:
    """Simpan konfigurasi ensemble untuk reproducibility."""
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    
    data = {
        "best_models": best_models,
        "model_weights": {
            h: [
                {"model_type": w.model_type, "weight": w.weight, 
                 "horizon": w.horizon, "validation_score": w.validation_score}
                for w in weights
            ]
            for h, weights in model_weights.items()
        }
    }
    path.write_text(json.dumps(data, indent=2))
    log.info(f"Ensemble config saved to {path}")


def load_ensemble_config(path: Path) -> tuple[dict[str, str], dict[str, list[ModelWeight]]]:
    """Load konfigurasi ensemble."""
    import json
    data = json.loads(path.read_text())
    
    best_models = data.get("best_models", {})
    
    model_weights = {}
    for h, weights in data.get("model_weights", {}).items():
        model_weights[h] = [
            ModelWeight(
                model_type=w["model_type"],
                weight=w["weight"],
                horizon=w["horizon"],
                validation_score=w["validation_score"]
            )
            for w in weights
        ]
    
    return best_models, model_weights