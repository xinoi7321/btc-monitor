"""Registry strategi: pilihan modular per horizon."""
from __future__ import annotations

from typing import Any

from .strategy import Strategy
from .reversal import ReversalStrategy


class StrategyRegistry:
    """Registry yang dapat membangun strategi per (horizon, symbol).

    Konfigurasi strategi (fee, slippage, min_rr) diambil dari Settings supaya
    konsisten dengan backtest dan live.
    """

    def __init__(self, calibrator: Any = None, fee_bps: float = 2.0,
                 slippage_bps: float = 1.0, min_rr: float = 1.5) -> None:
        self._calibrator = calibrator
        self._fee_bps = fee_bps
        self._slippage_bps = slippage_bps
        self._min_rr = min_rr

    def get(self, horizon: str, name: str = "reversal", symbol: str = "") -> Strategy | None:
        if name == "reversal":
            return ReversalStrategy(horizon=horizon, calibrator=self._calibrator,
                                     symbol=symbol, fee_bps=self._fee_bps,
                                     slippage_bps=self._slippage_bps, min_rr=self._min_rr)
        return None


def build_strategy_registry() -> dict[str, dict[str, Strategy]]:
    """Kembalikan {horizon: {nama_strategi: Strategy instance}} (legacy, tanpa calibrator)."""
    registry: dict[str, dict[str, Strategy]] = {}
    for horizon in ("5m", "15m", "1h", "4h"):
        registry[horizon] = {
            "reversal": ReversalStrategy(horizon=horizon),
        }
    return registry


def get_strategy(registry: dict[str, dict[str, Strategy]], horizon: str,
                 name: str = "reversal") -> Strategy | None:
    return registry.get(horizon, {}).get(name)


__all__ = ["StrategyRegistry", "build_strategy_registry", "get_strategy"]