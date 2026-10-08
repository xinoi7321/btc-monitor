"""Probability calibration: Platt scaling (sigmoid) and Isotonic regression.

Kalibrasi dilakukan pada validation set (chronological split), BUKAN pada test set.
Hasil kalibrasi disimpan dan dipakai untuk inference.
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("ml.calibration")

CalibratorType = Any  # PlattScaler | IsotonicCalibrator


@dataclass
class CalibrationResult:
    """Hasil kalibrasi untuk satu model (LONG atau SHORT)."""
    calibrator_type: str  # "platt" | "isotonic"
    params: dict  # parameters untuk rekonstruksi
    n_samples: int
    log_loss_before: float
    log_loss_after: float
    brier_before: float
    brier_after: float


class PlattScaler:
    """Platt scaling (sigmoid calibration): 1 / (1 + exp(A * x + B)).

    A dan B di-fit pada validation set menggunakan gradient descent sederhana.
    """

    def __init__(self, A: float = 1.0, B: float = 0.0):
        self.A = A
        self.B = B
        self.is_fitted = False

    def fit(self, probs: np.ndarray, y: np.ndarray, max_iter: int = 100, lr: float = 0.01) -> "PlattScaler":
        """Fit Platt scaler menggunakan gradient descent pada log-loss."""
        # Clip probabilities untuk numerik stability
        eps = 1e-7
        p = np.clip(probs, eps, 1 - eps)

        # Inisialisasi dengan heuristic (Lewis et al.)
        pos = np.sum(y == 1)
        neg = np.sum(y == 0)
        if pos > 0 and neg > 0:
            self.B = np.log(neg / pos)
        else:
            self.B = 0.0
        self.A = 1.0

        for _ in range(max_iter):
            # Sigmoid
            z = self.A * p + self.B
            pred = 1.0 / (1.0 + np.exp(-z))

            # Gradient log-loss
            grad_A = np.mean((pred - y) * p)
            grad_B = np.mean(pred - y)

            self.A -= lr * grad_A
            self.B -= lr * grad_B

            # Early stopping
            if abs(grad_A) < 1e-6 and abs(grad_B) < 1e-6:
                break

        self.is_fitted = True
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("PlattScaler belum di-fit")
        eps = 1e-7
        p = np.clip(probs, eps, 1 - eps)
        z = self.A * p + self.B
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict:
        return {"type": "platt", "A": float(self.A), "B": float(self.B)}

    @classmethod
    def from_dict(cls, d: dict) -> "PlattScaler":
        cal = cls(A=d["A"], B=d["B"])
        cal.is_fitted = True
        return cal


class IsotonicCalibrator:
    """Isotonic regression calibration (piecewise constant, monotonic).

    Menggunakan PAVA (Pool Adjacent Violators Algorithm).
    Lebih fleksibel tapi butuh lebih banyak data validation.
    """

    def __init__(self):
        self.x_bins: np.ndarray | None = None
        self.y_bins: np.ndarray | None = None
        self.is_fitted = False

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        # Sort by predicted probability
        order = np.argsort(probs)
        x = probs[order]
        y_sorted = y[order]

        # PAVA: pool adjacent violators
        n = len(x)
        blocks = [[x[i], y_sorted[i], 1] for i in range(n)]  # [mean_x, mean_y, count]

        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(blocks) - 1:
                if blocks[i][1] > blocks[i + 1][1]:  # violation: y_i > y_{i+1}
                    # Pool
                    w1, w2 = blocks[i][2], blocks[i + 1][2]
                    new_x = (blocks[i][0] * w1 + blocks[i + 1][0] * w2) / (w1 + w2)
                    new_y = (blocks[i][1] * w1 + blocks[i + 1][1] * w2) / (w1 + w2)
                    blocks[i] = [new_x, new_y, w1 + w2]
                    del blocks[i + 1]
                    changed = True
                else:
                    i += 1

        self.x_bins = np.array([b[0] for b in blocks])
        self.y_bins = np.array([b[1] for b in blocks])
        self.is_fitted = True
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("IsotonicCalibrator belum di-fit")
        # Linear interpolation between bins
        return np.interp(probs, self.x_bins, self.y_bins, left=self.y_bins[0], right=self.y_bins[-1])

    def to_dict(self) -> dict:
        return {
            "type": "isotonic",
            "x_bins": self.x_bins.tolist() if self.x_bins is not None else [],
            "y_bins": self.y_bins.tolist() if self.y_bins is not None else [],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "IsotonicCalibrator":
        cal = cls()
        cal.x_bins = np.array(d["x_bins"], dtype=np.float64)
        cal.y_bins = np.array(d["y_bins"], dtype=np.float64)
        cal.is_fitted = True
        return cal


def _log_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def _brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean((y_true - y_pred) ** 2)


def calibrate_model(probs_train: np.ndarray, y_train: np.ndarray,
                    probs_val: np.ndarray, y_val: np.ndarray,
                    method: str = "platt") -> tuple[CalibratorType, CalibrationResult]:
    """Kalibrasi model pada validation set.

    Args:
        probs_train: prediksi probabilitas pada train set (untuk baseline metrics)
        y_train: label train
        probs_val: prediksi probabilitas pada validation set
        y_val: label validation
        method: "platt" atau "isotonic"

    Returns:
        (calibrator, CalibrationResult)
    """
    if method == "platt":
        calibrator = PlattScaler().fit(probs_val, y_val)
    elif method == "isotonic":
        calibrator = IsotonicCalibrator().fit(probs_val, y_val)
    else:
        raise ValueError(f"Metode kalibrasi tidak dikenal: {method}")

    # Metrics before/after pada validation set
    ll_before = _log_loss(y_val, probs_val)
    bs_before = _brier_score(y_val, probs_val)

    probs_cal = calibrator.transform(probs_val)
    ll_after = _log_loss(y_val, probs_cal)
    bs_after = _brier_score(y_val, probs_cal)

    result = CalibrationResult(
        calibrator_type=method,
        params=calibrator.to_dict(),
        n_samples=len(y_val),
        log_loss_before=ll_before,
        log_loss_after=ll_after,
        brier_before=bs_before,
        brier_after=bs_after,
    )

    log.info(f"Calibration ({method}): LL {ll_before:.4f} -> {ll_after:.4f}, "
             f"Brier {bs_before:.4f} -> {bs_after:.4f}, n={len(y_val)}")
    return calibrator, result


def load_calibrator(path: Path) -> CalibratorType:
    """Load calibrator dari file."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    if data["type"] == "platt":
        return PlattScaler.from_dict(data)
    elif data["type"] == "isotonic":
        return IsotonicCalibrator.from_dict(data)
    else:
        raise ValueError(f"Calibrator type tidak dikenal: {data['type']}")


def save_calibrator(calibrator: CalibratorType, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(calibrator.to_dict(), f)