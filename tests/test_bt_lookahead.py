"""Pencegahan look-ahead bias: keputusan masa lalu tidak boleh berubah bila masa depan diubah."""
import asyncio

import pytest

from app.backtesting.runner import run_engine_period
from app.engine import Engine
from tests.bt_helpers import T0, bt_settings, engulf_series, mk, random_walk


def run(coro):
    return asyncio.run(coro)


def _decisions(res, until_open_time):
    sigs = sorted((x["candle_ts"], x["pattern"], x["side"], x["status"])
                  for x in res["signals"] if x["candle_ts"] < until_open_time)
    entries = [(t.entry_time, t.side, t.qty, round(t.entry_price, 8))
               for t in res["trades"] if t.entry_time <= until_open_time]
    return sigs, entries


@pytest.mark.parametrize("variant", ["pattern", "sma_baseline"])
@pytest.mark.parametrize("confirm", [False, True])
def test_future_candles_do_not_change_past_decisions(variant, confirm):
    s, cfg = bt_settings(entry_confirm=confirm, min_confidence=0.0)
    prefix = random_walk(400, T0, seed=3)
    last = prefix[-1]
    out = {}
    for name, seed in (("A", 11), ("B", 99)):
        fut = random_walk(300, last.open_time + 60_000, seed=seed, base=last.close, vol=0.01 if name == "B" else 0.002)
        out[name] = run(run_engine_period(s, cfg, prefix + fut, [], variant))
    cut = prefix[-3].open_time  # sisakan 2 candle terakhir (status konfirmasi bisa bergantung candle berikut)
    a, b = _decisions(out["A"], cut), _decisions(out["B"], cut)
    assert a == b
    assert len(a[0]) > 0  # ada sinyal yang dibandingkan (tes tidak kosong)


def test_store_never_contains_future_candles(monkeypatch):
    seen = []
    orig = Engine.handle_closed_candle

    async def spy(self, c):
        n, a, b = self.store.candle_span(c.symbol, c.interval)
        seen.append((b, c.open_time))
        assert b is None or b < c.open_time, "store sudah berisi candle >= candle yang sedang diproses"
        await orig(self, c)
        assert self.store.candle_span(c.symbol, c.interval)[2] == c.open_time

    monkeypatch.setattr(Engine, "handle_closed_candle", spy)
    s, cfg = bt_settings()
    run(run_engine_period(s, cfg, random_walk(120, T0, 1), [], "pattern"))
    assert len(seen) == 120


def test_entry_fills_at_next_open_not_signal_close():
    # sinyal LONG di close 104; candle berikut dibuka gap-up di 120
    tail = [(120.0, 121.0, 119.5, 120.5)]
    s, cfg = bt_settings(paper_slippage_bps=10.0, fill_model="next_open")
    res = run(run_engine_period(s, cfg, engulf_series(tail=tail), [], "pattern"))
    t = res["trades"][0]
    assert t.entry_price == pytest.approx(120.0 * 1.001)

    s2, cfg2 = bt_settings(paper_slippage_bps=10.0, fill_model="signal_close")
    res2 = run(run_engine_period(s2, cfg2, engulf_series(tail=tail), [], "pattern"))
    assert res2["trades"][0].entry_price == pytest.approx(104.0 * 1.001)
