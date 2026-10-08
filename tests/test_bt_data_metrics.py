import dataclasses

import pytest

from app.backtesting.data import (BacktestDataError, check_candles, enforce_gap_policy, fingerprint,
                                  load_candles)
from app.backtesting.metrics import compute_metrics
from app.backtesting.strategies import SmaCrossMatcher, buy_and_hold
from app.backtesting.venue import TradeRecord
from app.storage.sqlite_store import SqliteStore
from tests.bt_helpers import T0, mk, random_walk


def test_empty_data_raises_helpful_error():
    store = SqliteStore(":memory:")
    with pytest.raises(BacktestDataError, match="fetch"):
        load_candles(store, "BTCUSDT", "1m", None, None)


def test_duplicates_order_invalid_and_gaps_flagged_not_filled():
    cs = random_walk(10, T0, 1)
    messy = [cs[0], cs[1], cs[1], cs[3], cs[2], cs[5], cs[6],
             dataclasses.replace(cs[7], high=cs[7].low - 1)]  # OHLC tidak valid
    clean, q = check_candles(messy, "1m")
    assert [c.open_time for c in clean] == [cs[i].open_time for i in (0, 1, 2, 3, 5, 6)]
    assert q.duplicates == 1 and q.conflicting_duplicates == 0
    assert q.out_of_order >= 1 and q.invalid == 1
    assert q.missing_candles == 1 and q.gaps[0]["missing"] == 1  # candle ke-4 hilang, TIDAK diisi
    assert len(clean) == 6


def test_conflicting_duplicate_counted_and_first_kept():
    a = mk(T0, 100, 101, 99, 100)
    b = mk(T0, 100, 105, 99, 104)
    clean, q = check_candles([a, b], "1m")
    assert q.conflicting_duplicates == 1 and clean[0].close == 100


def test_gap_policy_gate():
    cs = random_walk(100, T0, 2)
    _, q = check_candles(cs[:40] + cs[60:], "1m")
    with pytest.raises(BacktestDataError, match="allow-gaps"):
        enforce_gap_policy(q, 0.005, False)
    enforce_gap_policy(q, 0.005, True)  # diizinkan eksplisit


def test_store_range_is_half_open_and_sorted():
    store = SqliteStore(":memory:")
    cs = random_walk(50, T0, 3)
    store.upsert_candles(cs[::-1])
    got = store.get_candles_range("BTCUSDT", "1m", cs[10].open_time, cs[20].open_time)
    assert [c.open_time for c in got] == [c.open_time for c in cs[10:20]]
    assert fingerprint(got) == fingerprint(cs[10:20]) != fingerprint(cs[11:21])


def _tr(net, fees=0.0, slip=0.0, reason="take_profit"):
    return TradeRecord("LONG", 1, 0, 1, 100, 100, 100, 100, reason, net + fees, fees, slip, net, 100)


def test_metrics_known_values():
    trades = [_tr(10, 1, 0.5), _tr(-4, 1, 0.5), _tr(6, 1, 0.5), _tr(-2, 1, 0.5)]
    curve = [(1, 1000), (2, 1010), (3, 1006), (4, 1012), (5, 1010)]
    m = compute_metrics(1000.0, trades, curve, [0, 0.5, 0.5, 0.5, 0])
    assert m["n_trades"] == 4 and m["win_rate"] == 0.5
    assert m["profit_factor"] == pytest.approx(16 / 6, abs=1e-4)
    assert m["net_pnl"] == 10 and m["net_return_pct"] == 1.0 and m["final_equity"] == 1010
    assert m["expectancy_per_trade"] == 2.5
    assert m["max_drawdown_usd"] == 4.0 and m["max_drawdown_pct"] == pytest.approx(4 / 1010 * 100, abs=1e-3)
    assert m["fees_total"] == 4 and m["slippage_total"] == 2 and m["gross_pnl_before_costs"] == 16
    assert m["avg_exposure_pct"] == pytest.approx(30.0) and m["time_in_market_pct"] == 60.0
    assert m["expectancy_ci95"] is None  # 4 trade < 5: CI sengaja tidak dihitung
    m6 = compute_metrics(1000.0, trades + [_tr(3), _tr(-1)], curve, [0] * 5)
    lo, hi = m6["expectancy_ci95"]
    assert lo <= m6["expectancy_per_trade"] <= hi
    assert compute_metrics(1000.0, trades + [_tr(3), _tr(-1)], curve, [0] * 5)["expectancy_ci95"] == m6["expectancy_ci95"]  # seed tetap


def test_metrics_edge_cases():
    m0 = compute_metrics(1000.0, [], [(1, 1000)], [0])
    assert m0["n_trades"] == 0 and m0["win_rate"] is None and m0["profit_factor"] is None
    m1 = compute_metrics(1000.0, [_tr(5)], [(1, 1005)], [0.1])
    assert m1["profit_factor"] is None and m1["expectancy_ci95"] is None  # tanpa rugi / sampel < 5
    dd = compute_metrics(1000.0, [], [(1, 1000), (2, 1100), (3, 900), (4, 1000)], [0] * 4)
    assert dd["max_drawdown_usd"] == 200 and dd["max_drawdown_pct"] == pytest.approx(200 / 1100 * 100, abs=1e-3)


def test_buy_and_hold_flat_price_loses_exactly_the_costs():
    flat = [mk(T0 + i * 60_000, 100, 100, 100, 100) for i in range(5)]
    tr, curve, expo = buy_and_hold(flat, 1000.0, slippage_bps=10, fee_bps=5)
    t = tr[0]
    assert t.net_pnl == pytest.approx((100 * 0.999 - 100 * 1.001) * t.qty - (100 * 1.001 + 100 * 0.999) * t.qty * 0.0005)
    assert t.net_pnl < 0 and expo == pytest.approx(1 / 1.0, rel=1e-3)
    capped, _, e2 = buy_and_hold(flat, 1000.0, 10, 5, notional_cap=500.0)
    assert capped[0].notional == pytest.approx(500.0 / 1.0005, rel=1e-3) and e2 == pytest.approx(0.5, rel=1e-2)


def test_sma_cross_fires_only_on_cross_and_respects_gaps():
    up = [mk(T0 + i * 60_000, 100 - i * 0.1, 101, 99, 100 - i * 0.1) for i in range(60)]
    m = SmaCrossMatcher(50)
    assert m.match(up, 1.0) is None  # tren turun, tidak ada cross naik
    jump = up + [mk(T0 + 60 * 60_000, 80, 120, 79, 120)]
    s = m.match(jump, 1.0)
    assert s and s.side == "LONG"
    assert m.match(up[:30] + jump[40:], 1.0) is None  # gap -> tidak ada sinyal
