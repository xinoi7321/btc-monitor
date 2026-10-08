"""Test untuk multi-engine scanning, quality, dan prob_calibrator."""
import asyncio
import time

import pytest

from app.config import Settings
from app.models import Candle, INTERVAL_MS
from app.quality import assess_liquidity, assess_quality
from app.signals.reversal import ReversalStrategy
from app.storage.sqlite_store import SqliteStore
from app.universe import CoinSpec
from tests.helpers import make_candles


def run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------- quality
def test_assess_quality_fresh_contiguous():
    step = INTERVAL_MS["5m"]
    now = int(time.time() * 1000)
    recent = make_candles([100, 101, 102, 103], interval="5m",
                          start=now - 3 * step)
    dq = assess_quality(recent, "TESTUSDT", "5m", min_candles=3, fresh_sec=600)
    assert dq.candle_count == 4
    assert dq.fresh is True
    assert dq.gap is False
    assert len(dq.issues) == 0


def test_assess_quality_stale_and_gappy():
    step = INTERVAL_MS["15m"]
    now = int(time.time() * 1000)
    old = make_candles([100, 101, 102], interval="15m",
                        start=now - 3600 * 1000)  # 1 jam lalu, stale
    dq = assess_quality(old, "TESTUSDT", "15m", min_candles=3, fresh_sec=120)
    assert dq.fresh is False
    assert "stale" in dq.issues[0]


def test_assess_liquidity_scores():
    step = INTERVAL_MS["5m"]
    now = int(time.time() * 1000)
    cs = make_candles([100.0 + i * 0.1 for i in range(20)], interval="5m",
                       start=now - 19 * step, vol=1000.0)
    li = assess_liquidity(cs, "TESTUSDT", "5m", min_daily_vol_usd=1000.0)
    assert li.quote_volume_usd > 0
    assert li.avg_spread_bps > 0
    assert li.score in ("good", "moderate", "thin", "unknown")


# --------------------------------------------------------------------------- prob_calibrator
def test_prob_calibrator_empty_returns_unvalidated(tmp_path):
    from app.prob_calibrator import ProbCalibrator
    cal = ProbCalibrator(tmp_path / "nonexistent")
    rec = cal.get("reversal", "0.1.0", "BTCUSDT", "5m")
    pe = cal.to_prob_estimate(rec)
    assert pe.prob is None
    assert "belum" in pe.definition.lower()


def test_prob_calibrator_reads_backtest_results(tmp_path):
    from app.prob_calibrator import ProbCalibrator
    import json
    run_dir = tmp_path / "bt_results"
    run_dir.mkdir()
    (run_dir / "run1").mkdir()
    (run_dir / "run1" / "results.json").write_text(json.dumps({
        "config": {"backtest": {"strategy": "reversal"}},
        "data": {"symbol": "BTCUSDT", "interval": "15m",
                 "test": {"range_utc": ["a", "b"]}},
        "reproducibility": {"strategy_version": "0.1.0"},
        "results": {"test": {"pattern": {"n_trades": 50, "n_wins": 30}}},
    }))
    cal = ProbCalibrator(run_dir)
    rec = cal.get("reversal", "0.1.0", "BTCUSDT", "15m")
    assert rec is not None
    assert rec.samples == 50
    assert rec.prob == 0.6
    pe = cal.to_prob_estimate(rec)
    assert pe.calibrated is True
    assert pe.prob == 0.6
    assert pe.samples == 50


# --------------------------------------------------------------------------- reversal strategy
def test_reversal_strategy_produces_opportunity():
    step = INTERVAL_MS["5m"]
    now = int(time.time() * 1000)
    closes = [100 + (0.5 if i % 2 else -0.5) for i in range(38)] + [97.0, 104.0]
    candles = make_candles(closes, interval="5m", start=now - (len(closes) + 2) * step)
    strat = ReversalStrategy(horizon="5m", min_rr=0.95, symbol="BTCUSDT")
    result = strat.evaluate(candles)
    assert len(result.opportunities) == 1
    opp = result.opportunities[0]
    assert opp.side == "LONG"
    assert opp.horizon == "5m"
    assert opp.tp1 > opp.entry_zone[1]
    assert opp.stop_loss < opp.entry_zone[0]
    assert opp.risk_reward > 0
    assert "belum tervalidasi" in opp.prob_definition


def test_reversal_strategy_rejects_low_rr():
    step = INTERVAL_MS["5m"]
    now = int(time.time() * 1000)
    closes = [100] * 40
    candles = make_candles(closes, interval="5m", start=now - (len(closes) + 2) * step, spread=0.01)
    strat = ReversalStrategy(horizon="5m", min_rr=999.0, symbol="BTCUSDT")
    result = strat.evaluate(candles)
    assert len(result.opportunities) == 0


# --------------------------------------------------------------------------- multi_engine
def _make_engine(tmp_path, coins=None):
    from app.multi_engine import MultiSymbolEngine
    class FakeRest:
        async def backfill(self, symbol, interval, start_time, end_time=None, limit=1000):
            step = INTERVAL_MS[interval]
            now = int(time.time() * 1000)
            start = max(start_time, now - 600 * step)
            n = min(250, (now - start) // step)
            closes = [100 + (0.3 if i % 2 else -0.3) for i in range(n)]
            base = start
            out = []
            for i, c in enumerate(closes):
                o = closes[i - 1] if i > 0 else 100
                out.append(Candle(symbol, interval, base + i * step, o,
                                  max(o, c) + 0.5, min(o, c) - 0.5, c, 100.0,
                                  base + (i + 1) * step - 1, 10, "rest"))
            return out
        async def close(self):
            pass
    s = Settings(intervals=("5m",), db_path=str(tmp_path / "test.db"),
                 horizon_backfill=(200, 200, 200, 200), opportunity_ttl_sec=600, min_rr=1.0)
    store = SqliteStore(s.db_path)
    return MultiSymbolEngine(s, rest=FakeRest(), store=store), store


def test_multi_engine_scan_collects_opportunities(tmp_path):
    eng, store = _make_engine(tmp_path)
    opps = run(eng.scan())
    assert isinstance(opps, list)
    # setidaknya ada koin yang di-scan
    assert len(eng.universe) > 0
    # semua opportunities yang ditemukan disimpan ke store
    if opps:
        saved = store.list_opportunities(limit=1000)
        assert len(saved) >= len(opps)
    run(eng.close())


def test_multi_engine_one_coin_failure_doesnt_stop_others(tmp_path):
    from app.multi_engine import MultiSymbolEngine
    class FailingRest:
        async def backfill(self, symbol, interval, start_time, end_time=None, limit=1000):
            if symbol.startswith("BAD"):
                raise RuntimeError("simulated network error")
            step = INTERVAL_MS[interval]
            now = int(time.time() * 1000)
            n = 250
            closes = [100 + (0.3 if i % 2 else -0.3) for i in range(n)]
            start = now - n * step
            return [Candle(symbol, interval, start + i * step, 100, 101, 99, closes[i], 100,
                           start + (i + 1) * step - 1, 10, "rest")
                    for i in range(n)]
        async def close(self):
            pass
    s = Settings(intervals=("5m",), db_path=str(tmp_path / "test.db"),
                 horizon_backfill=(200, 200, 200, 200), opportunity_ttl_sec=600, min_rr=1.0)
    store = SqliteStore(s.db_path)
    eng = MultiSymbolEngine(s, rest=FailingRest(), store=store)
    # Tambahkan koin baik dan buruk ke universe
    eng.universe = [
        CoinSpec("BTCUSDT", "BTC", "USDT", enabled=True),
        CoinSpec("BADUSDT", "BAD", "USDT", enabled=True),
    ]
    eng.active = [c for c in eng.universe if c.enabled]
    opps = run(eng.scan())
    assert any(k.startswith("BADUSDT") for k in eng.errors)
    # BTC tetap discan meski BAD gagal
    assert "BTCUSDT/5m" not in eng.errors
    run(eng.close())


def test_multi_engine_data_quality_tracked(tmp_path):
    eng, store = _make_engine(tmp_path)
    run(eng.scan())
    assert len(eng.data_quality) > 0
    for k, v in eng.data_quality.items():
        assert "data_quality" in v
    run(eng.close())
