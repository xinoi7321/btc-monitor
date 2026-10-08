"""Strategi reversal multi-horizon (5m/15m/1h/4h).

Aturan sinyal: pola candle reversal (engulfing, pin bar, volume breakout)
dengan konfirmasi next-bar. Tidak ada look-ahead, tidak ada data masa depan.
"""
from __future__ import annotations

import uuid
from typing import Any

from ..models import Candle, now_ms
from ..patterns.engine import PatternEngine
from ..probability import unvalidated
from ..prob_calibrator import ProbCalibrator
from .strategy import SignalOpportunity, Strategy, StrategyResult


class ReversalStrategy(Strategy):
    """Strategi reversal berbasis PatternEngine existing, diadaptasi multi-horizon."""
    name = "reversal"
    version = "0.1.0"
    horizons: tuple[str, ...] = ("5m", "15m", "1h", "4h")

    def __init__(self, horizon: str, fee_bps: float = 2.0, slippage_bps: float = 1.0,
                 ttl_sec: int | None = None,
                 calibrator: ProbCalibrator | None = None,
                 symbol: str = "",
                 min_rr: float = 1.5) -> None:
        if horizon not in self.horizons:
            raise ValueError(f"Horizon tidak didukung: {horizon}")
        self.horizon = horizon
        self.fee_bps = fee_bps
        self.slippage_bps = slippage_bps
        self.symbol = symbol
        self.min_rr = min_rr
        # TTL sinyal = 2x horizon (detik)
        self.ttl_sec = ttl_sec or _HORIZON_SEC[horizon] * 2
        self._calibrator = calibrator
        self._engine = PatternEngine(min_confidence=0.6, ttl_sec=self.ttl_sec,
                                     min_history=40, trend_filter=True,
                                     trend_lookback=20, volume_gate=True,
                                     min_volume_zscore=0.0)

    def evaluate(self, candles: list[Candle], **kwargs: Any) -> StrategyResult:
        result = StrategyResult(strategy=self.name, version=self.version, horizon=self.horizon)
        if not candles:
            result.skipped_reason = "tidak ada candle"
            result.data_quality = "insufficient_data"
            return result

        # Validasi data: gap, kontinuitas, kuantitas
        from ..patterns.matchers import contiguous
        window = candles[-40:]
        if not contiguous(window):
            result.skipped_reason = "ada gap candle pada 40 candle terakhir"
            result.data_quality = "gap"
            return result
        if len(candles) < 40:
            result.skipped_reason = "data kurang dari 40 candle"
            result.data_quality = "insufficient_data"
            return result

        signals = self._engine.evaluate(candles)
        chosen = self._engine.select(signals)
        if chosen is None:
            result.skipped_reason = "tidak ada sinyal yang lolos"
            result.data_quality = "ok"
            return result

        # Buat SignalOpportunity (analisis, bukan order)
        opp = self._build_opportunity(candles, chosen)
        if opp.risk_reward < self.min_rr:
            result.skipped_reason = f"RR {opp.risk_reward:.2f} di bawah minimum {self.min_rr}"
            result.data_quality = "ok"
            return result
        result.opportunities.append(opp)
        return result

    def _build_opportunity(self, candles: list[Candle], sig) -> SignalOpportunity:
        from ..levels import compute_levels
        now = now_ms()
        levels = compute_levels(candles, sig.side, self.horizon, vol_model_type="ewma")
        # Probabilitas: kalau ada calibrator, cari; kalau tidak, belum tervalidasi
        prob = unvalidated("belum ada backtest valid untuk kombinasi ini (strategi, koin, horizon). "
                            "Jalankan `python -m app.backtesting run` untuk mengisi.")
        if self._calibrator is not None:
            rec = self._calibrator.get(self.name, self.version, self.symbol, self.horizon)
            prob = self._calibrator.to_prob_estimate(rec)
        return SignalOpportunity(
            signal_id=uuid.uuid4().hex[:12],
            symbol=candles[-1].symbol,
            side=sig.side,
            horizon=self.horizon,
            pattern=sig.pattern,
            version=self.version,
            created_at=now,
            expires_at=now + self.ttl_sec * 1000,
            status="active",
            entry_zone=levels["entry_zone"],
            entry_zone_method=levels["entry_method"],
            tp1=levels["tp1"], tp2=levels["tp2"], tp3=levels["tp3"], tp4=levels["tp4"],
            tp_method=levels["tp_method"],
            stop_loss=levels["stop_loss"],
            stop_method=levels["stop_method"],
            trend_line=levels["trend_line"],
            trend_method=levels["trend_method"],
            risk_reward=levels["risk_reward"],
            prob_estimate=prob.prob,
            prob_definition=prob.definition,
            prob_samples=prob.samples,
            prob_ci=(prob.ci_low, prob.ci_high) if prob.ci_low is not None and prob.ci_high is not None else None,
            supporting=levels["supporting"],
            conflicting=levels["conflicting"],
            data_quality="ok",
            liquidity="unknown",
            fee_bps=self.fee_bps,
            slippage_bps=self.slippage_bps,
        )


# Horizon -> durasi candle dalam detik
_HORIZON_SEC: dict[str, int] = {
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
}


__all__ = ["ReversalStrategy"]