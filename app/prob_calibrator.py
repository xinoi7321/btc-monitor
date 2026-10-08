"""Kalibrator probabilitas berdasarkan hasil backtest yang sudah ada.

Prinsip:
- Probabilitas hanya ditampilkan jika sudah terkalibrasi pada data yang TIDAK
  dipakai untuk melatih/memilih model.
- Kami menyimpan hasil backtest ke file JSON (via runner) dan membaca ringkasan
  di sini. Jika belum ada backtest untuk kombinasi (strategi, horizon, koin),
  maka prob_estimate = None dan status = "belum tervalidasi".
- Format file: backtest_results/<run_id>/results.json (dihasilkan runner).
- Kami mencari file-file yang sudah ada dan mengekstrak metrics.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .probability import ProbEstimate, unvalidated, wilson_ci


@dataclass
class CalibrationRecord:
    """Satu rekord kalibrasi: hasil backtest untuk (strategi, horizon, koin)."""
    strategy: str
    version: str
    symbol: str
    horizon: str
    prob: float
    samples: int
    ci_low: float
    ci_high: float
    method: str
    data_range: dict[str, Any] = field(default_factory=dict)


class ProbCalibrator:
    """Membaca hasil backtest dan menyediakan prob_estimate terkalibrasi.

    Backtest harus sudah memisahkan train/dev/test secara kronologis. Kami
    hanya memakai data **test** (holdout) untuk kalibrasi. Jika tidak ada
    hasil backtest yang valid, kembalikan None.
    """

    def __init__(self, results_dir: str | Path = "backtest_results") -> None:
        self.results_dir = Path(results_dir)
        self._cache: dict[str, CalibrationRecord | None] = {}

    def _key(self, strategy: str, version: str, symbol: str, horizon: str) -> str:
        return f"{strategy}:{version}:{symbol}:{horizon}"

    def _scan_results(self) -> list[CalibrationRecord]:
        """Pindai semua results.json dan kumpulkan rekord kalibrasi (test period only)."""
        records: list[CalibrationRecord] = []
        if not self.results_dir.exists():
            return records
        for rf in sorted(self.results_dir.glob("*/results.json"), reverse=True):
            try:
                data = json.loads(rf.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            strat = data.get("config", {}).get("backtest", {}).get("strategy", "reversal")
            sym = data.get("data", {}).get("symbol", "")
            iv = data.get("data", {}).get("interval", "")
            sv = data.get("reproducibility", {}).get("strategy_version", "0.1.0")
            test_results = data.get("results", {}).get("test", {})
            pattern_res = test_results.get("pattern", {})
            n_trades = pattern_res.get("n_trades", 0)
            wins = pattern_res.get("n_wins", 0)
            ci = pattern_res.get("expectancy_ci95")
            if n_trades >= 30:
                p = wins / n_trades if n_trades else 0
                ci_low, ci_high = wilson_ci(wins, n_trades)
                records.append(CalibrationRecord(
                    strategy=strat, version=sv, symbol=sym, horizon=iv,
                    prob=round(p, 4), samples=n_trades,
                    ci_low=round(ci_low, 4), ci_high=round(ci_high, 4),
                    method="historical_win_rate_tp_before_sl",
                    data_range={
                        "test_range": data.get("data", {}).get("test", {}).get("range_utc", []),
                        "expectancy_ci95": ci,
                    },
                ))
        return records

    def load(self, force_refresh: bool = False) -> None:
        """Muat dan cache semua rekord kalibrasi."""
        if not force_refresh and self._cache:
            return
        self._cache = {}
        for rec in self._scan_results():
            self._cache[self._key(rec.strategy, rec.version, rec.symbol, rec.horizon)] = rec

    def get(self, strategy: str, version: str, symbol: str, horizon: str) -> CalibrationRecord | None:
        """Cari kalibrasi untuk kombinasi tertentu. Muat otomatis jika belum ada."""
        key = self._key(strategy, version, symbol, horizon)
        if key not in self._cache:
            self.load(force_refresh=True)
        return self._cache.get(key)

    def to_prob_estimate(self, rec: CalibrationRecord | None) -> ProbEstimate:
        """Konversi ke ProbEstimate untuk ditampilkan di UI."""
        if rec is None:
            return unvalidated("belum ada backtest valid untuk kombinasi ini (strategi, koin, horizon). "
                                "Jalankan `python -m app.backtesting run` untuk mengisi.")
        return ProbEstimate(
            prob=rec.prob,
            definition=(
                f"Probabilitas price mencapai TP1 sebelum SL dalam horizon {rec.horizon}. "
                f"Diukur dari {rec.samples} trade (test/holdout, bukan data latih) untuk {rec.symbol}."
            ),
            samples=rec.samples,
            ci_low=rec.ci_low,
            ci_high=rec.ci_high,
            calibrated=rec.samples >= 30,
            method=rec.method,
        )
