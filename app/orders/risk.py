from __future__ import annotations

import math
from dataclasses import dataclass

from ..config import Settings


@dataclass
class RiskConfig:
    equity_usd: float = 1000.0
    risk_per_trade_pct: float = 0.5
    atr_stop_mult: float = 1.5
    rr_ratio: float = 2.0
    max_notional_usd: float = 500.0
    max_daily_loss_usd: float = 30.0
    cooldown_sec: int = 300
    max_deviation_bps: float = 15.0
    qty_step: float = 0.0001
    min_qty: float = 0.0002

    @classmethod
    def from_settings(cls, s: Settings) -> "RiskConfig":
        return cls(s.equity_usd, s.risk_per_trade_pct, s.atr_stop_mult, s.rr_ratio,
                   s.max_notional_usd, s.max_daily_loss_usd, s.cooldown_sec,
                   s.max_deviation_bps, s.qty_step, s.min_qty)


def floor_to_step(x: float, step: float) -> float:
    return round(math.floor(x / step + 1e-9) * step, 10)


def position_size(equity: float, price: float, atr_value: float, cfg: RiskConfig) -> float:
    """Fixed-fractional berbasis ATR: risiko uang = equity * risk%, jarak stop = ATR * mult.
    Dibatasi max_notional (pengaman keras)."""
    stop_dist = atr_value * cfg.atr_stop_mult
    if stop_dist <= 0 or price <= 0:
        return 0.0
    qty = (equity * cfg.risk_per_trade_pct / 100.0) / stop_dist
    qty = min(qty, cfg.max_notional_usd / price)
    return round(floor_to_step(qty, cfg.qty_step), 8)
