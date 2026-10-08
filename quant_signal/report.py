"""Langkah 5 & 7 (evaluasi): reliability table, simulasi sinyal ter-gerbang, dan vonis jujur."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from gate import breakeven_winrate, expected_value
from labeling import BarrierConfig

BINS = (0.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0001)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    denom = 1 + z**2 / n
    centre = (ph + z**2 / (2 * n)) / denom
    half = z * math.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def reliability_table(p: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Per bucket: prediksi rata-rata vs hit rate nyata (+ interval Wilson 95%)."""
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    ok = ~np.isnan(p) & ~np.isnan(y)
    p, y = p[ok], y[ok]
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (p >= lo) & (p < hi)
        n = int(m.sum())
        if n == 0:
            continue
        k = int(y[m].sum())
        wl, wh = wilson_interval(k, n)
        rows.append(
            {
                "bucket": f"{lo:.2f}-{min(hi, 1.0):.2f}",
                "n": n,
                "pred_mean": p[m].mean(),
                "hit_rate": k / n,
                "ci_low": wl,
                "ci_high": wh,
            }
        )
    return pd.DataFrame(rows)


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = ~np.isnan(p) & ~np.isnan(y)
    return float(np.mean((p[ok] - y[ok]) ** 2))


def pooled_candidates(preds: pd.DataFrame, lab: pd.DataFrame, model: str):
    """Gabungkan kandidat LONG dan SHORT jadi satu daftar (p, y) untuk reliability."""
    ps, ys = [], []
    for side in ("long", "short"):
        col = f"p_{side}_{model}"
        if col not in preds:
            continue
        p = preds[col].to_numpy()
        y = lab.loc[preds.index, f"{side}_label"].to_numpy()
        ps.append(p)
        ys.append(y)
    return np.concatenate(ps), np.concatenate(ys)


@dataclass
class GateResult:
    model: str
    threshold: float
    trades: pd.DataFrame
    stats: dict
    verdict: str


def simulate_gate(
    preds: pd.DataFrame,
    lab: pd.DataFrame,
    model: str,
    cfg: BarrierConfig,
    threshold: float = 0.75,
    min_signals: int = 100,
) -> GateResult:
    """Simulasikan sinyal yang benar-benar akan keluar: p >= threshold, EV > 0,
    dan tidak ada sinyal baru selama posisi sebelumnya belum selesai (tanpa tumpang tindih)."""
    pl = preds[f"p_long_{model}"].to_numpy()
    ps = preds[f"p_short_{model}"].to_numpy()
    pl = np.where(np.isnan(pl), -1, pl)
    ps = np.where(np.isnan(ps), -1, ps)
    side_is_long = pl >= ps
    p = np.where(side_is_long, pl, ps)

    idx = preds.index
    tp_frac = lab.loc[idx, "tp_frac"].to_numpy()
    sl_frac = lab.loc[idx, "sl_frac"].to_numpy()
    ev = p * (tp_frac - cfg.cost_frac) - (1 - p) * (sl_frac + cfg.cost_frac)

    mask = (p >= threshold) & (ev > 0)
    order = np.flatnonzero(mask)
    pos = preds["pos"].to_numpy()

    last_end = -1
    rows = []
    for i in order:
        if pos[i] <= last_end:
            continue
        side = "long" if side_is_long[i] else "short"
        row = lab.loc[idx[i]]
        end = int(row[f"{side}_end"])
        if end < 0:
            continue
        last_end = end
        rows.append(
            {
                "time": idx[i],
                "side": side.upper(),
                "p": p[i],
                "ev_pred": ev[i],
                "outcome": int(row[f"{side}_outcome"]),
                "win": int(row[f"{side}_outcome"] == 1),
                "net_ret": float(row[f"{side}_net_ret"]),
            }
        )
    trades = pd.DataFrame(rows)

    n = len(trades)
    stats: dict = {"n_signals": n}
    if n == 0:
        stats.update(hit_rate=float("nan"), mean_p=float("nan"))
        return GateResult(model, threshold, trades, stats, "TIDAK ADA SINYAL >= ambang di data OOS")

    k = int(trades["win"].sum())
    wl, wh = wilson_interval(k, n)
    eq = (1 + trades["net_ret"]).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    be = float(
        np.mean([breakeven_winrate(t, s, cfg.cost_frac) for t, s in zip(tp_frac[mask], sl_frac[mask])])
    )
    stats.update(
        hit_rate=k / n,
        ci_low=wl,
        ci_high=wh,
        mean_p=float(trades["p"].mean()),
        breakeven_winrate=be,
        mean_net_ret=float(trades["net_ret"].mean()),
        total_return=float(eq.iloc[-1] - 1),
        max_drawdown=dd,
    )

    if n >= 10 and stats["mean_p"] > wh:
        # bukti kuat walau sampel kecil: klaim sistem berada di luar interval keyakinan hasil nyata
        verdict = "OVERCONFIDENT: sistem bilang lebih yakin dari kenyataan; jangan dipakai"
    elif n < min_signals:
        verdict = f"DATA BELUM CUKUP (n={n} < {min_signals}); jangan percaya hit rate ini"
    elif wl < be or stats["mean_net_ret"] <= 0:
        verdict = "BELUM TERBUKTI UNTUNG setelah biaya"
    else:
        verdict = "LAYAK LANJUT KE PAPER TRADING (bukan bukti final)"
    return GateResult(model, threshold, trades, stats, verdict)


def print_report(preds, lab, cfg: BarrierConfig, models, threshold=0.75, min_signals=100) -> dict:
    results = {}
    for m in models:
        if f"p_long_{m}" not in preds:
            continue
        p, y = pooled_candidates(preds, lab, m)
        print("=" * 72)
        print(f"MODEL: {m}   (Brier OOS = {brier(p, y):.4f}; base rate = {np.nanmean(y):.3f})")
        print("-" * 72)
        rt = reliability_table(p, y)
        print(rt.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        res = simulate_gate(preds, lab, m, cfg, threshold, min_signals)
        print("-" * 72)
        print(f"GERBANG p>={threshold:.2f} & EV>0 (tanpa posisi tumpang tindih)")
        for k_, v_ in res.stats.items():
            print(f"  {k_:>18}: {v_:.4f}" if isinstance(v_, float) else f"  {k_:>18}: {v_}")
        print(f"  VONIS: {res.verdict}")
        results[m] = res
    return results
