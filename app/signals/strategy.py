"""Dataclass untuk hasil analisis peluang (bukan order)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SignalOpportunity:
    """Satu peluang analisis yang siap ditampilkan di dashboard."""
    signal_id: str
    symbol: str
    side: str            # LONG | SHORT
    horizon: str         # 5m | 15m | 1h | 4h
    pattern: str
    version: str
    created_at: int      # ms
    expires_at: int      # ms
    status: str          # active | expired | invalid | insufficient_data
    entry_zone: tuple[float, float]
    entry_zone_method: str
    tp1: float | None
    tp2: float | None
    tp3: float | None
    tp4: float | None
    tp_method: str
    stop_loss: float
    stop_method: str
    trend_line: dict[str, Any] | None
    trend_method: str
    risk_reward: float
    prob_estimate: float | None      # 0..1, None = belum tervalidasi
    prob_definition: str
    prob_samples: int | None
    prob_ci: tuple[float, float] | None
    supporting: list[str]
    conflicting: list[str]
    data_quality: str
    liquidity: str
    fee_bps: float
    slippage_bps: float

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["entry_zone"] = list(self.entry_zone)
        d["prob_ci"] = list(self.prob_ci) if self.prob_ci else None
        return d


@dataclass
class StrategyResult:
    """Hasil evaluasi satu strategi pada satu koin."""
    strategy: str
    version: str
    horizon: str
    opportunities: list[SignalOpportunity] = field(default_factory=list)
    skipped_reason: str | None = None
    data_quality: str = "ok"
    notes: list[str] = field(default_factory=list)


class Strategy:
    """Base class. Setiap strategi override `evaluate`."""
    name: str = "base"
    version: str = "0.1.0"
    horizons: tuple[str, ...] = ()

    def evaluate(self, candles: list, **kwargs: Any) -> StrategyResult:  # pragma: no cover
        raise NotImplementedError

    def supports(self, horizon: str) -> bool:
        return horizon in self.horizons


__all__ = ["SignalOpportunity", "Strategy", "StrategyResult"]