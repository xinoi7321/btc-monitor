"""Langkah 3-5: model, validasi walk-forward (dengan purging), dan kalibrasi probabilitas.

Alur per fold (expanding window):
    [ ---- fit model ---- | -- kalibrasi -- ]  (purge)  [ ---- test (OOS) ---- ]

- Label yang "masa depannya" menembus batas test dibuang dari training (purging),
  supaya tidak ada kebocoran dari label yang bertumpang tindih.
- Kalibrator dilatih di potongan waktu terpisah dari model.
- Hasil akhir: probabilitas TERKALIBRASI out-of-sample untuk setiap candle uji.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class WFConfig:
    n_splits: int = 6
    initial_train_frac: float = 0.4
    calib_frac: float = 0.2
    min_fit_rows: int = 800
    models: tuple = ("logreg", "lgbm")
    isotonic_min_rows: int = 10000  # di bawah ini pakai Platt (sigmoid); isotonic di sampel kecil terlalu percaya diri di ekor
    seed: int = 7


def make_model(name: str, seed: int = 7):
    if name == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.5, max_iter=500),
        )
    if name == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=seed,
            verbose=-1,
        )
    raise ValueError(f"model tidak dikenal: {name}")


class _Platt:
    """Kalibrasi sigmoid pada logit skor mentah."""

    def fit(self, p, y):
        z = self._logit(p).reshape(-1, 1)
        self.lr = LogisticRegression(C=1e6, max_iter=500).fit(z, y)
        return self

    def predict(self, p):
        return self.lr.predict_proba(self._logit(p).reshape(-1, 1))[:, 1]

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))


def fit_calibrator(raw: np.ndarray, y: np.ndarray, isotonic_min_rows: int):
    if len(raw) >= isotonic_min_rows and len(np.unique(y)) == 2:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw, y)
        return iso
    return _Platt().fit(raw, y)


def _fold_bounds(n_rows: int, cfg: WFConfig):
    start = int(n_rows * cfg.initial_train_frac)
    block = (n_rows - start) // cfg.n_splits
    for k in range(cfg.n_splits):
        lo = start + k * block
        hi = n_rows if k == cfg.n_splits - 1 else lo + block
        yield k, lo, hi


def walk_forward_predict(
    X: pd.DataFrame,
    lab: pd.DataFrame,
    cfg: WFConfig = WFConfig(),
) -> pd.DataFrame:
    """Kembalikan probabilitas terkalibrasi OOS per model & sisi.

    X   : fitur (indeks sama dengan df)
    lab : output label_triple_barrier
    """
    pos_all = np.arange(len(X))
    feat_ok = X.notna().all(axis=1).to_numpy()
    results = []

    for side in ("long", "short"):
        y_all = lab[f"{side}_label"].to_numpy()
        end_all = lab[f"{side}_end"].to_numpy()
        usable = feat_ok & ~np.isnan(y_all)

        for fold, lo, hi in _fold_bounds(len(X), cfg):
            # purging: label harus sudah selesai SEBELUM test dimulai
            train_pos = pos_all[usable & (pos_all < lo) & (end_all < lo)]
            if len(train_pos) < cfg.min_fit_rows * 1.5:
                continue

            cut = int(len(train_pos) * (1 - cfg.calib_frac))
            calib_start_pos = train_pos[cut]
            fit_pos = train_pos[:cut]
            fit_pos = fit_pos[end_all[fit_pos] < calib_start_pos]   # purge fit vs calib
            calib_pos = train_pos[cut:]
            if len(fit_pos) < cfg.min_fit_rows:
                continue

            test_pos = pos_all[feat_ok & (pos_all >= lo) & (pos_all < hi)]
            if len(test_pos) == 0:
                continue

            part = pd.DataFrame({"pos": test_pos, "fold": fold}, index=X.index[test_pos])
            y_fit = y_all[fit_pos].astype(int)
            y_cal = y_all[calib_pos].astype(int)
            if len(np.unique(y_fit)) < 2 or len(np.unique(y_cal)) < 2:
                continue

            for name in cfg.models:
                model = make_model(name, cfg.seed)
                model.fit(X.iloc[fit_pos], y_fit)
                raw_cal = model.predict_proba(X.iloc[calib_pos])[:, 1]
                calibrator = fit_calibrator(raw_cal, y_cal, cfg.isotonic_min_rows)
                raw_test = model.predict_proba(X.iloc[test_pos])[:, 1]
                cal_fn = calibrator.predict if hasattr(calibrator, "predict") else calibrator.transform
                part[f"p_{side}_{name}"] = np.clip(cal_fn(raw_test), 0.01, 0.99)

            part["side"] = side
            results.append(part)

    if not results:
        raise RuntimeError("Tidak ada fold yang valid; data terlalu sedikit untuk walk-forward.")

    out = None
    for side in ("long", "short"):
        frames = [r.drop(columns="side") for r in results if (r["side"] == side).all()]
        if not frames:
            continue
        side_df = pd.concat(frames)
        out = side_df if out is None else out.join(
            side_df.drop(columns=["pos", "fold"]), how="outer"
        )
    return out.sort_index()
