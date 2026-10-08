from app.models import Candle
from app.patterns.engine import PatternEngine
from app.patterns.features import atr, correlation, volume_zscore
from app.patterns.matchers import EngulfingMatcher, PinBarMatcher, ShapeMatcher, VolumeBreakoutMatcher
from tests.helpers import make_candles


def flat(n=40, base=100.0):
    return [base + (0.5 if i % 2 else -0.5) for i in range(n)]


def test_atr_positive():
    assert atr(make_candles(flat())) > 0


def test_bullish_engulfing():
    cs = make_candles(flat(38) + [97.0, 104.0], spread=0.5)
    a = atr(cs[-30:])
    s = EngulfingMatcher().match(cs, a)
    assert s and s.side == "LONG" and s.pattern == "bullish_engulfing"


def test_bearish_engulfing():
    cs = make_candles(flat(38) + [103.0, 96.0])
    s = EngulfingMatcher().match(cs, atr(cs[-30:]))
    assert s and s.side == "SHORT"


def test_hammer():
    cs = make_candles(flat(39) + [100.0], spread=0.5)
    last = cs[-1]
    cs[-1] = Candle(last.symbol, last.interval, last.open_time, 100.0, 100.4, 92.0, 100.2,
                    10, last.close_time, 10)
    s = PinBarMatcher().match(cs, atr(cs[-30:]))
    assert s and s.pattern == "hammer" and s.side == "LONG"


def test_volume_breakout_needs_volume():
    cs = make_candles(flat(40))
    cs.append(make_candles([110.0], start=cs[-1].open_time + 60_000, vol=10.0)[0])
    assert VolumeBreakoutMatcher().match(cs, 1.0) is None
    cs[-1].volume = 500.0
    cs[-1].volume = 500.0
    # volume dasar identik (sd=0) -> z=0; beri variasi
    for i, c in enumerate(cs[:-1]):
        c.volume = 10.0 + (i % 3)
    s = VolumeBreakoutMatcher().match(cs, 1.0)
    assert s and s.side == "LONG"


def test_shape_v_bottom():
    closes = flat(28) + [110, 108, 106, 104, 102, 100, 102, 104, 106, 108, 110, 112]
    cs = make_candles(closes)
    s = ShapeMatcher().match(cs, 1.0)
    assert s and s.side == "LONG"
    assert correlation([1, 2, 3], [2, 4, 6]) > 0.999


def test_engine_gap_guard_and_conflict():
    eng = PatternEngine()
    cs = make_candles(flat(38) + [97.0, 104.0])
    assert any(s.side == "LONG" for s in eng.evaluate(cs))
    del cs[20]  # gap
    assert eng.evaluate(cs) == []


def test_select_conflict_drops():
    from app.models import Signal
    eng = PatternEngine(min_confidence=0.5)
    a = Signal("a", "1m", "LONG", 0.8, 100, 0, 1)
    b = Signal("b", "1m", "SHORT", 0.7, 100, 0, 1)
    assert eng.select([a, b]) is None and a.status == "dropped_conflict"
    assert eng.select([a]) is a
