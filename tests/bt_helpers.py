"""Helper tes backtest: candle sintetis terkontrol + Settings backtest."""
from __future__ import annotations

import random

from app.backtesting.runner import BacktestConfig, backtest_settings
from app.config import Settings
from app.models import INTERVAL_MS, Candle
from tests.helpers import make_candles

T0 = 1_700_000_040_000  # kelipatan 60_000 (2023-11-14T22:14:00Z)
DAY0 = 1_700_006_400_000  # 2023-11-15T00:00:00Z


def flat(n=38, base=100.0):
    return [base + (0.5 if i % 2 else -0.5) for i in range(n)]


def mk(open_time, o, h, l, c, interval="1m", vol=10.0):
    step = INTERVAL_MS[interval]
    return Candle("BTCUSDT", interval, open_time, o, h, l, c, vol, open_time + step - 1, 10, "rest")


def engulf_series(start=T0, tail=None):
    """38 candle datar + bearish 97 + bullish engulfing 104 (sinyal LONG di candle ke-39)."""
    cs = make_candles(flat(38) + [97.0, 104.0], start=start, spread=0.5)
    for extra in tail or []:
        last = cs[-1]
        cs.append(mk(last.open_time + 60_000, *extra))
    return cs


def random_walk(n, start, seed, interval="1m", base=100.0, vol=0.004):
    rng = random.Random(seed)
    step = INTERVAL_MS[interval]
    out, p = [], base
    for i in range(n):
        o, c = p, p * (1 + rng.gauss(0, vol))
        out.append(Candle("BTCUSDT", interval, start + i * step, o, max(o, c) * (1 + abs(rng.gauss(0, vol / 2))),
                          min(o, c) * (1 - abs(rng.gauss(0, vol / 2))), c, 10 + abs(rng.gauss(0, 5)),
                          start + (i + 1) * step - 1, 10, "rest"))
        p = c
    return out


def bt_settings(**kw):
    """Settings + BacktestConfig untuk tes (interval 1m, tanpa confirm, qty kecil boleh)."""
    base = dict(intervals=("1m",), db_path=":memory:", cooldown_sec=0, min_confidence=0.5,
                min_qty=0.001, qty_step=0.001, entry_confirm=False, max_deviation_bps=10_000.0,
                paper_fee_bps=0.0, paper_slippage_bps=0.0)
    cfg_kw = {k: kw.pop(k) for k in list(kw) if k in ("fill_model", "kill_resume", "baseline_sma", "equity")}
    base.update(kw)
    s = Settings(**base)
    cfg = BacktestConfig("BTCUSDT", "1m", **cfg_kw)
    return backtest_settings(s, cfg), cfg
