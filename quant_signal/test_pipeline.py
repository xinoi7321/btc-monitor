import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import synthetic_ohlcv
from features import build_features
from gate import breakeven_winrate, expected_value, should_emit
from labeling import BarrierConfig, label_triple_barrier
from report import reliability_table, wilson_interval
from walkforward import WFConfig, walk_forward_predict

CFG = BarrierConfig(horizon=3, k_tp=1.0, k_sl=1.0, atr_period=1, fee_bps=0, slippage_bps=0)


def _df(rows):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"]).assign(volume=1.0)


BASE = (100, 101, 99, 100)  # candle 0 -> ATR = 2, entry = open candle 1 = 100, TP=102, SL=98


def test_long_tp_first():
    df = _df([BASE, (100, 101, 99.5, 100), (100, 102.5, 99, 102), (102, 103, 101, 102)])
    lab = label_triple_barrier(df, CFG)
    assert lab.loc[0, "long_outcome"] == 1 and lab.loc[0, "long_label"] == 1
    assert lab.loc[0, "long_end"] == 2
    assert lab.loc[0, "short_outcome"] == -1 and lab.loc[0, "short_label"] == 0


def test_same_candle_counts_as_sl():
    df = _df([BASE, (100, 103, 97, 100), (100, 101, 99, 100), (100, 101, 99, 100)])
    lab = label_triple_barrier(df, CFG)
    assert lab.loc[0, "long_outcome"] == -1
    assert lab.loc[0, "short_outcome"] == -1


def test_timeout_label_zero_and_end():
    flat = (100, 100.5, 99.5, 100)
    df = _df([BASE, flat, flat, flat, flat])
    lab = label_triple_barrier(df, CFG)
    assert lab.loc[0, "long_outcome"] == 0 and lab.loc[0, "long_label"] == 0
    assert lab.loc[0, "long_end"] == 3


def test_incomplete_future_is_nan():
    flat = (100, 100.5, 99.5, 100)
    df = _df([BASE, flat, flat, flat, flat])
    lab = label_triple_barrier(df, CFG)
    assert np.isnan(lab["long_label"].iloc[-1])
    assert np.isnan(lab["long_label"].iloc[-2])


def test_costs_reduce_net_return():
    cfg = BarrierConfig(horizon=3, k_tp=1.0, k_sl=1.0, atr_period=1, fee_bps=5, slippage_bps=2)
    df = _df([BASE, (100, 101, 99.5, 100), (100, 102.5, 99, 102), (102, 103, 101, 102)])
    lab = label_triple_barrier(df, cfg)
    gross = 0.02
    assert abs(lab.loc[0, "long_net_ret"] - (gross - cfg.cost_frac)) < 1e-9


def test_features_have_no_lookahead():
    df = synthetic_ohlcv(n=600, seed=3)
    f1 = build_features(df)
    df2 = df.copy()
    df2.iloc[400:, :] = df2.iloc[400:, :] * 1.5   # ubah masa depan
    f2 = build_features(df2)
    pd.testing.assert_frame_equal(f1.iloc[:400], f2.iloc[:400])


def test_gate_logic():
    assert not should_emit(0.74, 0.01, 0.01, 0.0014)
    assert should_emit(0.80, 0.01, 0.01, 0.0014)
    assert not should_emit(float("nan"), 0.01, 0.01, 0.0014)
    # 75% tapi TP sangat kecil vs SL besar -> EV negatif -> ditolak
    assert not should_emit(0.76, 0.001, 0.02, 0.0014)
    assert expected_value(0.5, 0.01, 0.01, 0.0) == 0
    assert abs(breakeven_winrate(0.01, 0.01, 0.0) - 0.5) < 1e-12


def test_wilson_and_reliability():
    lo, hi = wilson_interval(15, 20)
    assert lo < 0.75 < hi
    rt = reliability_table(np.array([0.8] * 10), np.array([1] * 8 + [0] * 2))
    assert rt.loc[0, "hit_rate"] == 0.8


def test_walk_forward_outputs_valid_probabilities():
    df = synthetic_ohlcv(n=7000, seed=5)
    cfg = BarrierConfig()
    lab = label_triple_barrier(df, cfg)
    X = build_features(df)
    preds = walk_forward_predict(X, lab, WFConfig(n_splits=3, models=("logreg",)))
    for c in ("p_long_logreg", "p_short_logreg"):
        v = preds[c].dropna()
        assert len(v) > 0 and v.between(0, 1).all()
    # OOS: tidak ada baris uji sebelum 40% data
    assert preds["pos"].min() >= int(len(df) * 0.4)
