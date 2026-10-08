"""Langkah 1: triple-barrier labeling.

Pertanyaan yang dijawab label ini (sama persis dengan yang kamu pakai saat trading):
    "Entry di harga X, apakah TP kena SEBELUM SL dalam maksimal N candle?"

Aturan (semua konservatif dan eksplisit):
- Sinyal dibuat saat candle t CLOSE. Entry diasumsikan di OPEN candle t+1.
- TP/SL dihitung dari ATR candle t (data yang sudah diketahui saat sinyal).
- Pengecekan mulai dari candle t+1 sampai t+N.
- Kalau TP dan SL tersentuh di candle yang sama -> dianggap SL (konservatif).
- Kalau tidak ada yang tersentuh sampai N candle -> TIMEOUT, label 0, keluar di close candle t+N.
- Baris yang masa depannya belum lengkap (ujung data) dan belum selesai -> label NaN (dibuang).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

OUTCOME_TP = 1
OUTCOME_SL = -1
OUTCOME_TIMEOUT = 0


@dataclass(frozen=True)
class BarrierConfig:
    horizon: int = 16        # N candle maksimum posisi dipegang
    k_tp: float = 1.0        # jarak TP = k_tp * ATR
    k_sl: float = 1.5        # jarak SL = k_sl * ATR
    atr_period: int = 14
    fee_bps: float = 5.0     # fee per sisi (basis poin)
    slippage_bps: float = 2.0  # slippage per sisi (basis poin)

    @property
    def cost_frac(self) -> float:
        """Biaya round-trip sebagai fraksi harga."""
        return 2 * (self.fee_bps + self.slippage_bps) / 1e4


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def label_triple_barrier(df: pd.DataFrame, cfg: BarrierConfig = BarrierConfig()) -> pd.DataFrame:
    """Hasilkan label untuk LONG dan SHORT di setiap candle.

    Kolom output (posisi = indeks integer baris, bukan timestamp):
        entry, atr, tp_frac, sl_frac
        {side}_label    1 jika TP kena duluan, 0 jika SL/timeout, NaN jika belum bisa ditentukan
        {side}_outcome  1 TP, -1 SL, 0 timeout
        {side}_end      posisi candle tempat posisi selesai (dipakai untuk purging)
        {side}_net_ret  return bersih (fraksi harga) setelah biaya
    """
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    n = len(df)
    pos = np.arange(n)

    a = atr(df, cfg.atr_period).to_numpy()
    entry = np.full(n, np.nan)
    entry[:-1] = o[1:]

    valid = ~np.isnan(entry) & ~np.isnan(a)
    dist_tp = cfg.k_tp * a
    dist_sl = cfg.k_sl * a

    out = pd.DataFrame(
        {
            "entry": entry,
            "atr": a,
            "tp_frac": dist_tp / entry,
            "sl_frac": dist_sl / entry,
        }
    )

    for side, sgn in (("long", 1), ("short", -1)):
        tp = entry + sgn * dist_tp
        sl = entry - sgn * dist_sl

        outcome = np.zeros(n, dtype=np.int8)
        end = np.full(n, -1, dtype=np.int64)
        exit_price = np.full(n, np.nan)
        resolved = np.zeros(n, dtype=bool)

        for step in range(1, cfg.horizon + 1):
            hj = np.full(n, np.nan)
            lj = np.full(n, np.nan)
            if step < n:
                hj[: n - step] = h[step:]
                lj[: n - step] = l[step:]

            if side == "long":
                hit_tp = hj >= tp
                hit_sl = lj <= sl
            else:
                hit_tp = lj <= tp
                hit_sl = hj >= sl

            active = valid & ~resolved & ~np.isnan(hj)
            sl_now = active & hit_sl                 # SL menang jika sama-sama kena
            tp_now = active & hit_tp & ~hit_sl

            outcome[tp_now] = OUTCOME_TP
            exit_price[tp_now] = tp[tp_now]
            end[tp_now] = pos[tp_now] + step

            outcome[sl_now] = OUTCOME_SL
            exit_price[sl_now] = sl[sl_now]
            end[sl_now] = pos[sl_now] + step

            resolved |= tp_now | sl_now

        # timeout: hanya jika seluruh horizon tersedia
        full_future = pos + cfg.horizon <= n - 1
        timeout = valid & ~resolved & full_future
        cj = np.full(n, np.nan)
        cj[: n - cfg.horizon] = c[cfg.horizon:]
        exit_price[timeout] = cj[timeout]
        end[timeout] = pos[timeout] + cfg.horizon
        outcome[timeout] = OUTCOME_TIMEOUT

        decided = resolved | timeout
        label = np.where(decided, (outcome == OUTCOME_TP).astype(float), np.nan)
        gross = sgn * (exit_price - entry) / entry
        net = np.where(decided, gross - cfg.cost_frac, np.nan)
        end = np.where(decided, end, -1)

        out[f"{side}_label"] = label
        out[f"{side}_outcome"] = np.where(decided, outcome, 0)
        out[f"{side}_end"] = end
        out[f"{side}_net_ret"] = net

    out.index = df.index
    return out
