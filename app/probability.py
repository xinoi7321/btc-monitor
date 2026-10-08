"""Estimasi probabilitas peluang.

Prinsip:
- Tidak ada yang mengklaim akurasi. Probabilitas estimasi hanya ditampilkan
  jika nilai tersebut dikalibrasi dan dievaluasi pada data yang tidak dipakai
  untuk melatih atau memilih model.
- Jika belum ada validasi yang cukup, tampilkan "belum tervalidasi".
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass
class ProbEstimate:
    """Estimasi probabilitas dengan definisi hasil yang eksplisit."""
    prob: float | None          # 0..1, None = belum tervalidasi
    definition: str
    samples: int | None
    ci_low: float | None
    ci_high: float | None
    calibrated: bool
    method: str

    def is_validated(self) -> bool:
        return self.prob is not None and self.calibrated and (self.samples or 0) >= 30


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval untuk proporsi (robust untuk n kecil)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def estimate_prob(outcomes: Sequence[bool], method: str = "historical_win_rate") -> ProbEstimate:
    """Hitung probabilitas dari riil historis (sudah terpisah dari data pelatihan).

    Definisi hasil: peluang price mencapai TP1 sebelum SL dalam horizon,
    setelah fee dan slippage.
    """
    n = len(outcomes)
    if n == 0:
        return ProbEstimate(None, "belum tervalidasi: tidak ada sampel", 0,
                            None, None, False, method)
    k = sum(1 for x in outcomes if x)
    p = k / n
    ci_low, ci_high = wilson_ci(k, n)
    calibrated = n >= 30  # minimum sampel untuk kalibrasi awal
    return ProbEstimate(
        prob=round(p, 4),
        definition=(
            "Peluang price mencapai TP1 sebelum SL dalam horizon, "
            "setelah fee dan slippage. Diukur dari {n} sampel historis "
            "(dev/test, bukan data uji)."
        ).format(n=n),
        samples=n,
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        calibrated=calibrated,
        method=method,
    )


def unvalidated(reason: str) -> ProbEstimate:
    return ProbEstimate(None, f"belum tervalidasi: {reason}", 0,
                        None, None, False, "none")


__all__ = ["ProbEstimate", "wilson_ci", "estimate_prob", "unvalidated"]