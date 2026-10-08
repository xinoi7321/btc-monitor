"""ML Models: LightGBM primary, Logistic Regression baseline.

Model terpisah per horizon. Training dengan chronological split.
"""
from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

log = logging.getLogger("ml.models")

ModelType = Literal["lightgbm", "logistic", "random_walk", "majority_class", "arima", "garch"]


@dataclass(frozen=True)
class ModelConfig:
    """Konfigurasi model. Di-freeze untuk reproduktibilitas."""
    model_type: ModelType = "lightgbm"
    # LightGBM params
    lgb_params: dict[str, Any] = field(default_factory=lambda: {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "min_data_in_leaf": 50,
        "verbose": -1,
        "n_estimators": 2000,
        "early_stopping_rounds": 100,
        "seed": 42,
        "deterministic": True,
        "force_col_wise": True,
    })
    # Logistic Regression params
    lr_params: dict[str, Any] = field(default_factory=lambda: {
        "C": 1.0,
        "penalty": "l2",
        "solver": "lbfgs",
        "max_iter": 1000,
        "random_state": 42,
        "class_weight": "balanced",
    })


DEFAULT_MODEL_CONFIG = ModelConfig()


class BaseModel:
    """Base class untuk model ML."""

    def __init__(self, config: ModelConfig = DEFAULT_MODEL_CONFIG):
        self.config = config
        self.model = None
        self.feature_names: list[str] = []
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str],
            X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> None:
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path: Path) -> "BaseModel":
        raise NotImplementedError


class LightGBMModel(BaseModel):
    """LightGBM classifier untuk binary classification."""

    def __init__(self, config: ModelConfig = DEFAULT_MODEL_CONFIG):
        super().__init__(config)
        self._lgb = None

    def _import_lgb(self):
        if self._lgb is None:
            try:
                import lightgbm as lgb
                self._lgb = lgb
            except ImportError:
                raise RuntimeError("LightGBM tidak terinstall. Install dengan: pip install lightgbm")
        return self._lgb

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str],
            X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> None:
        lgb = self._import_lgb()
        self.feature_names = feature_names

        params = self.config.lgb_params.copy()
        n_estimators = params.pop("n_estimators")
        early_stopping = params.pop("early_stopping_rounds", None)

        train_data = lgb.Dataset(X, label=y, feature_name=feature_names, free_raw_data=False)

        if X_val is not None and y_val is not None:
            val_data = lgb.Dataset(X_val, label=y_val, feature_name=feature_names, free_raw_data=False)
            self.model = lgb.train(
                params, train_data, num_boost_round=n_estimators,
                valid_sets=[train_data, val_data], valid_names=["train", "valid"],
                callbacks=[lgb.early_stopping(early_stopping), lgb.log_evaluation(0)]
            )
        else:
            self.model = lgb.train(params, train_data, num_boost_round=n_estimators)

        self.is_fitted = True
        log.info(f"LightGBM trained: {self.model.num_trees()} trees")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model belum di-fit")
        # LightGBM returns probability of positive class for binary
        return self.model.predict(X, num_iteration=self.model.best_iteration)

    def save(self, path: Path) -> None:
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model belum di-fit, tidak bisa disimpan")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> "LightGBMModel":
        lgb = cls()._import_lgb()
        model = cls()
        model.model = lgb.Booster(model_file=str(path))
        model.is_fitted = True
        model.feature_names = model.model.feature_name()
        return model

    def get_feature_importance(self) -> dict[str, float]:
        if not self.is_fitted or self.model is None:
            return {}
        importance = self.model.feature_importance(importance_type="gain")
        return dict(zip(self.feature_names, importance.tolist()))


class LogisticRegressionModel(BaseModel):
    """Logistic Regression baseline."""

    def __init__(self, config: ModelConfig = DEFAULT_MODEL_CONFIG):
        super().__init__(config)
        self._sklearn = None

    def _import_sklearn(self):
        if self._sklearn is None:
            try:
                from sklearn.linear_model import LogisticRegression
                from sklearn.preprocessing import StandardScaler
                self._sklearn = (LogisticRegression, StandardScaler)
            except ImportError:
                raise RuntimeError("scikit-learn tidak terinstall. Install dengan: pip install scikit-learn")
        return self._sklearn

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str],
            X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> None:
        LogisticRegression, StandardScaler = self._import_sklearn()
        self.feature_names = feature_names

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.model = LogisticRegression(**self.config.lr_params)
        self.model.fit(X_scaled, y)

        self.is_fitted = True
        log.info("LogisticRegression trained")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model belum di-fit")
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def save(self, path: Path) -> None:
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model belum di-fit, tidak bisa disimpan")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler,
                         "feature_names": self.feature_names}, f)

    @classmethod
    def load(cls, path: Path) -> "LogisticRegressionModel":
        model = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        model.model = data["model"]
        model.scaler = data["scaler"]
        model.feature_names = data["feature_names"]
        model.is_fitted = True
        return model


class MajorityClassModel(BaseModel):
    """Baseline: selalu prediksi kelas mayoritas dari training set.
    
    Berguna sebagai baseline minimum - model yang lebih kompleks
    harus mengalahkan ini secara signifikan.
    """
    
    def __init__(self, config: ModelConfig = DEFAULT_MODEL_CONFIG):
        super().__init__(config)
        self.majority_class = 0
        self.class_prior = 0.5

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str],
            X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> None:
        self.feature_names = feature_names
        # Kelas mayoritas (1 = positive)
        pos_rate = y.mean()
        self.majority_class = 1 if pos_rate > 0.5 else 0
        self.class_prior = max(pos_rate, 1 - pos_rate)
        self.is_fitted = True
        log.info(f"MajorityClassModel fitted: majority={self.majority_class}, prior={self.class_prior:.3f}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model belum di-fit")
        # Return prior probability for all samples
        n = X.shape[0]
        if self.majority_class == 1:
            return np.full(n, self.class_prior, dtype=np.float32)
        else:
            return np.full(n, 1 - self.class_prior, dtype=np.float32)

    def save(self, path: Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Model belum di-fit, tidak bisa disimpan")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "majority_class": self.majority_class,
                "class_prior": self.class_prior,
                "feature_names": self.feature_names
            }, f)

    @classmethod
    def load(cls, path: Path) -> "MajorityClassModel":
        model = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        model.majority_class = data["majority_class"]
        model.class_prior = data["class_prior"]
        model.feature_names = data["feature_names"]
        model.is_fitted = True
        return model


class RandomWalkModel(BaseModel):
    """Baseline: random walk / momentum-based prediction.
    
    Prediksi arah berdasarkan return terbaru (momentum).
    Jika return positif -> prediksi LONG, negatif -> SHORT.
    Probabilitas = sigmoid(scaled_recent_return).
    """
    
    def __init__(self, config: ModelConfig = DEFAULT_MODEL_CONFIG):
        super().__init__(config)
        self.lookback = 5  # jumlah candle untuk momentum
        self.scale = 100.0  # scaling factor untuk sigmoid

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str],
            X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> None:
        self.feature_names = feature_names
        # Random walk tidak butuh training, tapi simpan feature names
        self.is_fitted = True
        log.info("RandomWalkModel initialized (no training needed)")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model belum di-fit")
        # Gunakan return_1 (first feature) sebagai momentum signal
        # feature index 0 = ret_1
        if X.shape[1] > 0:
            recent_ret = X[:, 0]  # ret_1
            # Sigmoid untuk probabilitas
            prob = 1.0 / (1.0 + np.exp(-self.scale * recent_ret))
        else:
            prob = np.full(X.shape[0], 0.5)
        return prob.astype(np.float32)

    def save(self, path: Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Model belum di-fit, tidak bisa disimpan")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "lookback": self.lookback,
                "scale": self.scale,
                "feature_names": self.feature_names
            }, f)

    @classmethod
    def load(cls, path: Path) -> "RandomWalkModel":
        model = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        model.lookback = data.get("lookback", 5)
        model.scale = data.get("scale", 100.0)
        model.feature_names = data["feature_names"]
        model.is_fitted = True
        return model


class ARIMAModel(BaseModel):
    """ARIMA model untuk prediksi return, kemudian konversi ke probabilitas arah.
    
    Cocok untuk data stasioner. Untuk crypto, butuh differencing.
    """
    
    def __init__(self, config: ModelConfig = DEFAULT_MODEL_CONFIG):
        super().__init__(config)
        self.order = (1, 1, 1)  # default ARIMA(1,1,1)
        self._model = None
        self._statsmodels = None

    def _import_statsmodels(self):
        if self._statsmodels is None:
            try:
                from statsmodels.tsa.arima.model import ARIMA
                self._statsmodels = ARIMA
            except ImportError:
                raise RuntimeError("statsmodels tidak terinstall. Install dengan: pip install statsmodels")
        return self._statsmodels

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str],
            X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> None:
        self.feature_names = feature_names
        
        # ARIMA butuh time series data, bukan feature matrix
        # Kita butuh return series. Cari return_1 feature (index 0)
        if X.shape[1] == 0:
            raise ValueError("ARIMA butuh feature return_1")
        
        # Gunakan return_1 sebagai proxy untuk return series
        # Dalam implementasi nyata, butuh full return series dari candles
        # Di sini kita fit dummy model karena tidak punya full series
        self.is_fitted = True
        log.info("ARIMAModel initialized (dummy - butuh full return series untuk fit sebenarnya)")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model belum di-fit")
        # Dummy prediction: gunakan return_1 sebagai signal
        if X.shape[1] > 0:
            recent_ret = X[:, 0]  # ret_1
            prob = 1.0 / (1.0 + np.exp(-100.0 * recent_ret))
        else:
            prob = np.full(X.shape[0], 0.5)
        return prob.astype(np.float32)

    def save(self, path: Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Model belum di-fit, tidak bisa disimpan")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "order": self.order,
                "feature_names": self.feature_names
            }, f)

    @classmethod
    def load(cls, path: Path) -> "ARIMAModel":
        model = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        model.order = data.get("order", (1, 1, 1))
        model.feature_names = data["feature_names"]
        model.is_fitted = True
        return model


class GARCHModel(BaseModel):
    """GARCH(1,1) untuk estimasi volatilitas kondisional.
    
    Output: volatilitas untuk risk management (SL/TP), BUKAN direction prediction.
    Untuk direction, gunakan model lain. GARCH di sini hanya sebagai baseline volatility.
    """
    
    def __init__(self, config: ModelConfig = DEFAULT_MODEL_CONFIG):
        super().__init__(config)
        self._arch = None

    def _import_arch(self):
        if self._arch is None:
            try:
                from arch import arch_model
                self._arch = arch_model
            except ImportError:
                raise RuntimeError("arch package tidak terinstall. Install dengan: pip install arch")
        return self._arch

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str],
            X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> None:
        self.feature_names = feature_names
        # Butuh return series untuk GARCH
        if X.shape[1] == 0:
            raise ValueError("GARCH butuh feature return")
        self.is_fitted = True
        log.info("GARCHModel initialized (dummy - butuh full return series untuk fit sebenarnya)")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model belum di-fit")
        # GARCH tidak prediksi arah, return 0.5
        return np.full(X.shape[0], 0.5, dtype=np.float32)

    def predict_vol(self, X: np.ndarray, horizon: int = 1) -> np.ndarray:
        """Prediksi volatilitas untuk horizon tertentu."""
        if not self.is_fitted:
            return np.full(X.shape[0], 0.02)
        # Dummy implementation
        return np.full(X.shape[0], 0.02)

    def save(self, path: Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Model belum di-fit, tidak bisa disimpan")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "feature_names": self.feature_names
            }, f)

    @classmethod
    def load(cls, path: Path) -> "GARCHModel":
        model = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        model.feature_names = data["feature_names"]
        model.is_fitted = True
        return model


def create_model(model_type: ModelType, config: ModelConfig = DEFAULT_MODEL_CONFIG) -> BaseModel:
    """Factory untuk membuat model."""
    if model_type == "lightgbm":
        return LightGBMModel(config)
    elif model_type == "logistic":
        return LogisticRegressionModel(config)
    elif model_type == "majority_class":
        return MajorityClassModel(config)
    elif model_type == "random_walk":
        return RandomWalkModel(config)
    elif model_type == "arima":
        return ARIMAModel(config)
    elif model_type == "garch":
        return GARCHModel(config)
    else:
        raise ValueError(f"Model type tidak dikenal: {model_type}")


@dataclass
class ModelBundle:
    """Bundle model LONG + SHORT untuk satu horizon."""
    horizon: str
    model_long: BaseModel
    model_short: BaseModel
    feature_names: list[str]
    target_config: Any  # TargetConfig
    model_config: ModelConfig
    metadata: dict = field(default_factory=dict)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (prob_long, prob_short)."""
        p_long = self.model_long.predict_proba(X)
        p_short = self.model_short.predict_proba(X)
        return p_long, p_short

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model_long.save(path / "model_long.txt")
        self.model_short.save(path / "model_short.txt")
        meta = {
            "horizon": self.horizon,
            "feature_names": self.feature_names,
            "target_config": {
                "fee_bps": self.target_config.fee_bps,
                "slippage_bps": self.target_config.slippage_bps,
                "sl_multiplier": self.target_config.sl_multiplier,
                "horizon_candles": self.target_config.horizon_candles,
                "target_type": self.target_config.target_type,
            },
            "model_config": {
                "model_type": self.model_config.model_type,
                "lgb_params": self.model_config.lgb_params,
                "lr_params": self.model_config.lr_params,
            },
            "metadata": self.metadata,
        }
        (path / "metadata.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: Path, model_type: ModelType) -> "ModelBundle":
        with open(path / "metadata.json") as f:
            meta = json.load(f)

        if model_type == "lightgbm":
            model_long = LightGBMModel.load(path / "model_long.txt")
            model_short = LightGBMModel.load(path / "model_short.txt")
        elif model_type == "logistic":
            model_long = LogisticRegressionModel.load(path / "model_long.pkl")
            model_short = LogisticRegressionModel.load(path / "model_short.pkl")
        else:
            raise ValueError(f"Model type tidak dikenal: {model_type}")

        from .targets import TargetConfig
        tc = meta["target_config"]
        # Backward compat: old models may have min_move_multiplier instead of sl_multiplier
        if "min_move_multiplier" in tc and "sl_multiplier" not in tc:
            tc["sl_multiplier"] = tc.pop("min_move_multiplier")
        target_config = TargetConfig(**tc)
        model_config = ModelConfig(**meta["model_config"])

        return cls(
            horizon=meta["horizon"],
            model_long=model_long,
            model_short=model_short,
            feature_names=meta["feature_names"],
            target_config=target_config,
            model_config=model_config,
            metadata=meta.get("metadata", {}),
        )