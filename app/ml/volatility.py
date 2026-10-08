"""Volatility models for risk management: SL/TP ranges, not direction prediction.

GARCH(1,1) untuk estimasi volatilitas kondisional, atau EWMA/historical volatility
sebagai fallback sederhana. Output: volatilitas tahunan/horizon untuk menentukan
entry zone, TP1-TP4, dan stop loss.

PENTING: Volatilitas model HANYA untuk rentang harga (SL/TP), bukan penentu arah.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..models import Candle

log = logging.getLogger("ml.volatility")

VolModelType = Literal["garch", "ewma", "historical", "parkinson", "garman_klass"]


@dataclass(frozen=True)
class VolatilityConfig:
    """Konfigurasi model volatilitas."""
    model_type: VolModelType = "ewma"  # default: EWMA (simple, robust)
    # EWMA params
    ewma_lambda: float = 0.94  # RiskMetrics standard
    # GARCH params (jika model_type="garch")
    garch_omega: float = 0.0
    garch_alpha: float = 0.1
    garch_beta: float = 0.85
    # Historical window (jika model_type="historical")
    hist_window: int = 100
    # Parkinson/Garman-Klass use high-low
    # Scaling
    annualization_factor: float = math.sqrt(365 * 24 * 60)  # 1m -> annual


DEFAULT_VOL_CONFIG = VolatilityConfig()


class BaseVolModel:
    """Base class untuk model volatilitas."""

    def __init__(self, config: VolatilityConfig = DEFAULT_VOL_CONFIG):
        self.config = config
        self.is_fitted = False
        self.current_vol: float = 0.0  # volatilitas saat ini (daily/std)

    def fit(self, returns: np.ndarray, highs: np.ndarray | None = None,
            lows: np.ndarray | None = None, opens: np.ndarray | None = None,
            closes: np.ndarray | None = None) -> "BaseVolModel":
        raise NotImplementedError

    def predict(self, horizon_minutes: int = 60) -> float:
        """Prediksi volatilitas untuk horizon tertentu (return std dev)."""
        raise NotImplementedError

    def get_vol_for_levels(self, horizon: str, candles: list[Candle]) -> dict[str, float]:
        """Get volatility estimates untuk perhitungan level (TP/SL/entry).

        Returns dict dengan key: 'daily_vol', 'horizon_vol', 'atr_proxy'
        """
        raise NotImplementedError


class EWMAVolModel(BaseVolModel):
    """Exponentially Weighted Moving Average volatility (RiskMetrics style).

    Simple, robust, tidak butuh fitting iteratif. Cocok untuk crypto 24/7.
    """

    def fit(self, returns: np.ndarray, highs: np.ndarray | None = None,
            lows: np.ndarray | None = None, opens: np.ndarray | None = None,
            closes: np.ndarray | None = None) -> "EWMAVolModel":
        if len(returns) < 2:
            self.current_vol = 0.02  # default 2% daily
            self.is_fitted = True
            return self

        lam = self.config.ewma_lambda
        var = np.zeros_like(returns)
        var[0] = returns[0] ** 2

        for i in range(1, len(returns)):
            var[i] = lam * var[i-1] + (1 - lam) * returns[i] ** 2

        self.current_vol = math.sqrt(var[-1])  # daily/std per period
        self.is_fitted = True
        return self

    def predict(self, horizon_minutes: int = 60) -> float:
        if not self.is_fitted:
            return 0.02
        # Scale to horizon
        periods_per_day = 1440 / horizon_minutes if horizon_minutes > 0 else 1
        return self.current_vol * math.sqrt(periods_per_day)

    def get_vol_for_levels(self, horizon: str, candles: list[Candle]) -> dict[str, float]:
        if not self.is_fitted:
            return {"daily_vol": 0.02, "horizon_vol": 0.02, "atr_proxy": 0.0}

        # Horizon mapping
        h_map = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}
        horizon_min = h_map.get(horizon, 60)

        daily_vol = self.current_vol * math.sqrt(1440)  # assuming 1m returns
        horizon_vol = self.current_vol * math.sqrt(horizon_min)

        # ATR proxy from recent candles
        atr_proxy = 0.0
        if len(candles) >= 14:
            trs = []
            for i in range(-14, 0):
                c = candles[i]
                pc = candles[i-1]
                tr = max(c.high - c.low, abs(c.high - pc.close), abs(c.low - pc.close))
                trs.append(tr)
            atr_proxy = np.mean(trs) / candles[-1].close if candles[-1].close > 0 else 0.0

        return {
            "daily_vol": daily_vol,
            "horizon_vol": horizon_vol,
            "atr_proxy": atr_proxy,
        }


class HistoricalVolModel(BaseVolModel):
    """Simple historical volatility (rolling std of returns)."""

    def fit(self, returns: np.ndarray, highs: np.ndarray | None = None,
            lows: np.ndarray | None = None, opens: np.ndarray | None = None,
            closes: np.ndarray | None = None) -> "HistoricalVolModel":
        if len(returns) < self.config.hist_window:
            self.current_vol = np.std(returns) if len(returns) > 1 else 0.02
        else:
            self.current_vol = np.std(returns[-self.config.hist_window:])
        self.is_fitted = True
        return self

    def predict(self, horizon_minutes: int = 60) -> float:
        if not self.is_fitted:
            return 0.02
        periods_per_day = 1440 / horizon_minutes if horizon_minutes > 0 else 1
        return self.current_vol * math.sqrt(periods_per_day)

    def get_vol_for_levels(self, horizon: str, candles: list[Candle]) -> dict[str, float]:
        if not self.is_fitted:
            return {"daily_vol": 0.02, "horizon_vol": 0.02, "atr_proxy": 0.0}

        h_map = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}
        horizon_min = h_map.get(horizon, 60)

        daily_vol = self.current_vol * math.sqrt(1440)
        horizon_vol = self.current_vol * math.sqrt(horizon_min)

        atr_proxy = 0.0
        if len(candles) >= 14:
            trs = []
            for i in range(-14, 0):
                c = candles[i]
                pc = candles[i-1]
                tr = max(c.high - c.low, abs(c.high - pc.close), abs(c.low - pc.close))
                trs.append(tr)
            atr_proxy = np.mean(trs) / candles[-1].close if candles[-1].close > 0 else 0.0

        return {
            "daily_vol": daily_vol,
            "horizon_vol": horizon_vol,
            "atr_proxy": atr_proxy,
        }


class ParkinsonVolModel(BaseVolModel):
    """Parkinson volatility estimator using high-low range.

    Lebih efisien dari close-to-close untuk data high-frequency.
    sigma^2 = (1/(4*ln(2)*N)) * sum(ln(high/low)^2)
    """

    def fit(self, returns: np.ndarray, highs: np.ndarray | None = None,
            lows: np.ndarray | None = None, opens: np.ndarray | None = None,
            closes: np.ndarray | None = None) -> "ParkinsonVolModel":
        if highs is None or lows is None or len(highs) < 10:
            return HistoricalVolModel(self.config).fit(returns)

        hl_ratio = np.log(highs / np.maximum(lows, 1e-10))
        self.current_vol = math.sqrt(np.mean(hl_ratio ** 2) / (4 * math.log(2)))
        self.is_fitted = True
        return self

    def predict(self, horizon_minutes: int = 60) -> float:
        if not self.is_fitted:
            return 0.02
        periods_per_day = 1440 / horizon_minutes if horizon_minutes > 0 else 1
        return self.current_vol * math.sqrt(periods_per_day)

    def get_vol_for_levels(self, horizon: str, candles: list[Candle]) -> dict[str, float]:
        if not self.is_fitted:
            return {"daily_vol": 0.02, "horizon_vol": 0.02, "atr_proxy": 0.0}

        h_map = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}
        horizon_min = h_map.get(horizon, 60)

        daily_vol = self.current_vol * math.sqrt(1440)
        horizon_vol = self.current_vol * math.sqrt(horizon_min)

        atr_proxy = 0.0
        if len(candles) >= 14:
            trs = []
            for i in range(-14, 0):
                c = candles[i]
                pc = candles[i-1]
                tr = max(c.high - c.low, abs(c.high - pc.close), abs(c.low - pc.close))
                trs.append(tr)
            atr_proxy = np.mean(trs) / candles[-1].close if candles[-1].close > 0 else 0.0

        return {
            "daily_vol": daily_vol,
            "horizon_vol": horizon_vol,
            "atr_proxy": atr_proxy,
        }


class GarmanKlassVolModel(BaseVolModel):
    """Garman-Klass volatility estimator (open, high, low, close).

    Lebih efisien lagi dari Parkinson.
    """

    def fit(self, returns: np.ndarray, highs: np.ndarray | None = None,
            lows: np.ndarray | None = None, opens: np.ndarray | None = None,
            closes: np.ndarray | None = None) -> "GarmanKlassVolModel":
        if highs is None or lows is None or opens is None or closes is None:
            return ParkinsonVolModel(self.config).fit(returns, highs, lows)

        if len(highs) < 10:
            return ParkinsonVolModel(self.config).fit(returns, highs, lows)

        hl = np.log(highs / np.maximum(lows, 1e-10))
        co = np.log(closes / np.maximum(opens, 1e-10))

        # Garman-Klass estimator
        var = 0.5 * np.mean(hl ** 2) - (2 * math.log(2) - 1) * np.mean(co ** 2)
        self.current_vol = math.sqrt(max(var, 1e-12))
        self.is_fitted = True
        return self

    def predict(self, horizon_minutes: int = 60) -> float:
        if not self.is_fitted:
            return 0.02
        periods_per_day = 1440 / horizon_minutes if horizon_minutes > 0 else 1
        return self.current_vol * math.sqrt(periods_per_day)

    def get_vol_for_levels(self, horizon: str, candles: list[Candle]) -> dict[str, float]:
        if not self.is_fitted:
            return {"daily_vol": 0.02, "horizon_vol": 0.02, "atr_proxy": 0.0}

        h_map = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}
        horizon_min = h_map.get(horizon, 60)

        daily_vol = self.current_vol * math.sqrt(1440)
        horizon_vol = self.current_vol * math.sqrt(horizon_min)

        atr_proxy = 0.0
        if len(candles) >= 14:
            trs = []
            for i in range(-14, 0):
                c = candles[i]
                pc = candles[i-1]
                tr = max(c.high - c.low, abs(c.high - pc.close), abs(c.low - pc.close))
                trs.append(tr)
            atr_proxy = np.mean(trs) / candles[-1].close if candles[-1].close > 0 else 0.0

        return {
            "daily_vol": daily_vol,
            "horizon_vol": horizon_vol,
            "atr_proxy": atr_proxy,
        }


# GARCH placeholder - requires arch package which may not be installed
class GARCHVolModel(BaseVolModel):
    """GARCH(1,1) volatility model.

    Requires: pip install arch
    Jika tidak tersedia, fallback ke EWMA.
    """

    def __init__(self, config: VolatilityConfig = DEFAULT_VOL_CONFIG):
        super().__init__(config)
        self._arch_model = None
        self._use_fallback = False

    def _try_import_arch(self):
        try:
            from arch import arch_model
            self._arch_model = arch_model
            return True
        except ImportError:
            return False

    def fit(self, returns: np.ndarray, highs: np.ndarray | None = None,
            lows: np.ndarray | None = None, opens: np.ndarray | None = None,
            closes: np.ndarray | None = None) -> "GARCHVolModel":
        if not self._try_import_arch():
            log.warning("arch package not installed, falling back to EWMA")
            self._use_fallback = True
            return EWMAVolModel(self.config).fit(returns)

        if len(returns) < 100:
            log.warning("Insufficient data for GARCH, falling back to EWMA")
            self._use_fallback = True
            return EWMAVolModel(self.config).fit(returns)

        try:
            # Scale returns to avoid numerical issues
            scaled_returns = returns * 100  # percentage
            model = self._arch_model(scaled_returns, vol='Garch', p=1, q=1,
                                     mean='Zero', dist='normal')
            result = model.fit(update_freq=0, disp='off')
            self._fitted_model = result
            self.current_vol = math.sqrt(result.conditional_volatility[-1]) / 100  # back to decimal
            self.is_fitted = True
        except Exception as e:
            log.warning(f"GARCH fit failed: {e}, falling back to EWMA")
            self._use_fallback = True
            return EWMAVolModel(self.config).fit(returns)

        return self

    def predict(self, horizon_minutes: int = 60) -> float:
        if self._use_fallback or not self.is_fitted:
            return 0.02
        try:
            forecast = self._fitted_model.forecast(horizon=1)
            cond_vol = math.sqrt(forecast.variance.values[-1, 0]) / 100
            periods_per_day = 1440 / horizon_minutes if horizon_minutes > 0 else 1
            return cond_vol * math.sqrt(periods_per_day)
        except Exception:
            return self.current_vol

    def get_vol_for_levels(self, horizon: str, candles: list[Candle]) -> dict[str, float]:
        if self._use_fallback or not self.is_fitted:
            return EWMAVolModel(self.config).get_vol_for_levels(horizon, candles)

        h_map = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}
        horizon_min = h_map.get(horizon, 60)

        daily_vol = self.current_vol * math.sqrt(1440)
        horizon_vol = self.current_vol * math.sqrt(horizon_min)

        atr_proxy = 0.0
        if len(candles) >= 14:
            trs = []
            for i in range(-14, 0):
                c = candles[i]
                pc = candles[i-1]
                tr = max(c.high - c.low, abs(c.high - pc.close), abs(c.low - pc.close))
                trs.append(tr)
            atr_proxy = np.mean(trs) / candles[-1].close if candles[-1].close > 0 else 0.0

        return {
            "daily_vol": daily_vol,
            "horizon_vol": horizon_vol,
            "atr_proxy": atr_proxy,
        }


def create_vol_model(model_type: VolModelType = "ewma",
                     config: VolatilityConfig = DEFAULT_VOL_CONFIG) -> BaseVolModel:
    """Factory untuk membuat model volatilitas."""
    models = {
        "ewma": EWMAVolModel,
        "historical": HistoricalVolModel,
        "parkinson": ParkinsonVolModel,
        "garman_klass": GarmanKlassVolModel,
        "garch": GARCHVolModel,
    }
    if model_type not in models:
        raise ValueError(f"Vol model type tidak dikenal: {model_type}")
    return models[model_type](config)


def estimate_volatility(candles: list[Candle], horizon: str,
                        model_type: VolModelType = "ewma",
                        config: VolatilityConfig = DEFAULT_VOL_CONFIG) -> dict[str, float]:
    """Estimate volatility dari candle data.

    Returns dict dengan daily_vol, horizon_vol, atr_proxy untuk perhitungan level.
    """
    if len(candles) < 20:
        return {"daily_vol": 0.02, "horizon_vol": 0.02, "atr_proxy": 0.0}

    closes = np.array([c.close for c in candles], dtype=np.float64)
    highs = np.array([c.high for c in candles], dtype=np.float64)
    lows = np.array([c.low for c in candles], dtype=np.float64)
    opens = np.array([c.open for c in candles], dtype=np.float64)

    # Log returns
    returns = np.diff(np.log(closes))

    model = create_vol_model(model_type, config)
    model.fit(returns, highs, lows, opens, closes)
    return model.get_vol_for_levels(horizon, candles)