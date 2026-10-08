"""Paket strategi sinyal multi-horizon (5m/15m/1h/4h).

Setiap strategi:
- menyatakan input data (candles),
- aturan sinyal (LONG/SHORT),
- horizon,
- asumsi biaya,
- kondisi invalidasi,
- versi.

Tidak ada yang mengirim order sungguhan. Hasil adalah "peluang analisis".
"""
from __future__ import annotations

from .strategy import SignalOpportunity, Strategy, StrategyResult
from .reversal import ReversalStrategy
from .registry import build_strategy_registry, get_strategy

__all__ = ["SignalOpportunity", "Strategy", "StrategyResult",
           "ReversalStrategy", "build_strategy_registry", "get_strategy"]