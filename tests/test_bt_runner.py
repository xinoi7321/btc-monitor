import asyncio
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.backtesting.data import BacktestDataError
from app.backtesting.runner import (DEFAULT_TUNED_WINDOWS, BacktestConfig, parse_iso, run_backtest,
                                    split_candles)
from app.config import Settings
from app.storage.sqlite_store import SqliteStore
from tests.bt_helpers import T0, random_walk

ROOT = Path(__file__).resolve().parents[1]


def run(c):
    return asyncio.run(c)


def _store(cs):
    st = SqliteStore(":memory:")
    st.upsert_candles(cs)
    return st


def _settings(**kw):
    return Settings(intervals=("1m",), min_confidence=0.0, min_qty=0.001, qty_step=0.001, **kw)


def _cfg(**kw):
    return BacktestConfig("BTCUSDT", "1m", min_period_bars=100, **kw)


def test_split_is_chronological_with_no_overlap():
    cs = random_walk(1000, T0, 5)
    dev, test = split_candles(cs, 0.6, None)
    assert len(dev) == 600 and dev[-1].open_time < test[0].open_time
    assert [c.open_time for c in dev + test] == [c.open_time for c in cs]  # tanpa shuffle
    d2, t2 = split_candles(cs, 0.6, cs[300].open_time)
    assert len(d2) == 300 and t2[0].open_time == cs[300].open_time


def test_full_run_outputs_reproducibility_and_no_trading_in_warmup(tmp_path):
    cs = random_walk(2500, T0, 7)
    out = run(run_backtest(_settings(), _cfg(), _store(cs), tmp_path, argv=["x"]))
    d = Path(out["output_dir"])
    saved = json.loads((d / "results.json").read_text())
    for key in ("config", "assumptions", "data", "results", "comparison_test", "warnings", "definitions", "reproducibility"):
        assert key in saved
    rep = saved["reproducibility"]
    assert rep["config_hash"] and rep["strategy_version"] and rep["data_fingerprint"]["test"]
    assert set(saved["results"]["test"]) == {"pattern", "sma_baseline", "buy_and_hold", "buy_and_hold_capped"}
    assert "lighter_api_key" not in json.dumps(saved["config"]) and "api_token" not in json.dumps(saved["config"])
    split = parse_iso(saved["data"]["split_open_time_utc"])
    for f in d.glob("signals_*_test.csv"):
        rows = list(csv.DictReader(f.open()))
        assert all(int(r["candle_ts"]) >= split for r in rows)  # warm-up tidak dievaluasi
    for f in d.glob("trades_*_test.csv"):
        assert all(int(r["entry_time"]) >= split for r in csv.DictReader(f.open()))


def test_deterministic_results(tmp_path):
    cs = random_walk(2000, T0, 8)
    a = run(run_backtest(_settings(), _cfg(), _store(cs)))
    b = run(run_backtest(_settings(), _cfg(), _store(cs)))
    assert a["reproducibility"]["result_digest"] == b["reproducibility"]["result_digest"]
    assert a["results"] == b["results"]


def test_costs_reduce_pattern_result_and_are_reported():
    cs = random_walk(2500, T0, 9)
    free = run(run_backtest(_settings(), _cfg(fee_bps=0.0, slippage_bps=0.0), _store(cs)))
    costly = run(run_backtest(_settings(), _cfg(fee_bps=10.0, slippage_bps=10.0), _store(cs)))
    f, c = free["results"]["test"]["pattern"], costly["results"]["test"]["pattern"]
    assert f["fees_total"] == 0 and f["slippage_total"] == 0
    assert c["n_trades"] == 0 or (c["fees_total"] > 0 and c["slippage_total"] > 0)
    if c["n_trades"] and f["n_trades"] == c["n_trades"]:
        assert c["net_pnl"] < f["net_pnl"]


def test_eval_log_warns_when_test_window_reused_with_other_config(tmp_path):
    cs = random_walk(2000, T0, 10)
    first = run(run_backtest(_settings(), _cfg(fee_bps=2.0), _store(cs), tmp_path))
    assert not any("konfigurasi lain" in w for w in first["warnings"])
    second = run(run_backtest(_settings(), _cfg(fee_bps=3.0), _store(cs), tmp_path))
    assert any("1 konfigurasi lain" in w for w in second["warnings"])
    log = (tmp_path / "eval_log.jsonl").read_text().splitlines()
    assert len(log) == 2 and json.loads(log[0])["config_hash"] != json.loads(log[1])["config_hash"]


def test_warns_when_test_overlaps_already_tuned_window():
    start = parse_iso("2026-09-20T00:00:00Z")
    cs = random_walk(2000, start, 11)
    tuned = [(parse_iso(a), parse_iso(b), l) for a, b, l in DEFAULT_TUNED_WINDOWS]
    out = run(run_backtest(_settings(), _cfg(tuned_windows=tuned), _store(cs)))
    assert any("sweep.py" in w for w in out["warnings"])


def test_gappy_data_refused_unless_allowed_and_gap_handled():
    cs = random_walk(1500, T0, 12)
    gappy = cs[:700] + cs[760:]
    with pytest.raises(BacktestDataError):
        run(run_backtest(_settings(), _cfg(), _store(gappy)))
    out = run(run_backtest(_settings(), _cfg(allow_gaps=True), _store(gappy)))
    assert out["data"]["quality"]["missing_candles"] == 60
    assert sum(r["pattern"]["gaps_handled"] for r in out["results"].values()) >= 1


def test_too_little_data_is_rejected():
    with pytest.raises(BacktestDataError, match="minimal"):
        run(run_backtest(_settings(), _cfg(), _store(random_walk(150, T0, 1))))


def test_no_network_no_lighter_no_credentials(monkeypatch):
    import socket
    def boom(*a, **k):
        raise AssertionError("backtest mencoba memakai jaringan")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    s = _settings(execution_mode="lighter", allow_live=True, lighter_api_key="SECRET-KEY-123")
    out = run(run_backtest(s, _cfg(), _store(random_walk(1500, T0, 13))))
    assert "SECRET-KEY-123" not in json.dumps(out, default=str)  # kredensial tidak ikut ke laporan
    assert out["config"]["settings"]["execution_mode"] == "paper" and not out["config"]["settings"]["allow_live"]


def test_lighter_module_never_imported_by_backtest_subprocess():
    code = (
        "import asyncio, sys\n"
        "from app.backtesting.runner import *\n"
        "from app.storage.sqlite_store import SqliteStore\n"
        "from tests.bt_helpers import random_walk, T0\n"
        "st=SqliteStore(':memory:'); st.upsert_candles(random_walk(1200,T0,2))\n"
        "s=Settings(intervals=('1m',),min_confidence=0.0,execution_mode='lighter',allow_live=True,lighter_api_key='k')\n"
        "asyncio.run(run_backtest(s,BacktestConfig('BTCUSDT','1m',min_period_bars=100),st))\n"
        "print('LIGHTER_LOADED' if any(m.startswith(('app.execution.lighter','lighter')) for m in sys.modules) else 'CLEAN')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    assert r.stdout.strip().endswith("CLEAN")
