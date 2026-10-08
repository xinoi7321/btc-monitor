from app.aggregation.candle_aggregator import CandleAggregator
from app.models import Trade

T0 = 1_700_000_040_000  # kelipatan 60_000


def tr(i, price, qty, ts):
    return Trade(i, price, qty, ts)


def test_builds_ohlcv_and_closes_on_next_bucket():
    a = CandleAggregator("BTCUSDT", "1m")
    assert a.on_trade(tr(1, 100, 1, T0 + 1000)) == []
    a.on_trade(tr(2, 105, 2, T0 + 2000))
    a.on_trade(tr(3, 98, 1, T0 + 3000))
    a.on_trade(tr(4, 101, 1, T0 + 59_000))
    closed = a.on_trade(tr(5, 102, 1, T0 + 60_500))
    assert len(closed) == 1
    c = closed[0]
    assert (c.open, c.high, c.low, c.close) == (100, 105, 98, 101)
    assert c.volume == 5 and c.trades == 4
    assert c.open_time == T0 and c.close_time == T0 + 59_999
    assert a.current.open_time == T0 + 60_000


def test_duplicate_and_late_trades():
    a = CandleAggregator("BTCUSDT", "1m")
    a.on_trade(tr(10, 100, 1, T0 + 1000))
    a.on_trade(tr(10, 999, 1, T0 + 1500))  # duplikat id
    assert a.dup_trades == 1 and a.current.high == 100
    a.on_trade(tr(11, 101, 1, T0 + 61_000))
    a.on_trade(tr(12, 50, 1, T0 + 30_000))  # bucket lama
    assert a.late_trades == 1 and a.current.low == 101


def test_flush_closes_quiet_candle_once():
    a = CandleAggregator("BTCUSDT", "1m")
    a.on_trade(tr(1, 100, 1, T0 + 1000))
    assert a.flush(T0 + 60_500) == []  # masih dalam grace
    out = a.flush(T0 + 62_500)
    assert len(out) == 1 and a.current is None
    assert a.flush(T0 + 70_000) == []
    # trade terlambat untuk bucket yang sudah di-flush tidak membuat candle duplikat
    assert a.on_trade(tr(2, 100, 1, T0 + 59_000)) == [] and a.current is None
