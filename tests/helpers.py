from app.models import INTERVAL_MS, Candle


def make_candles(closes, interval="1m", start=1_700_000_040_000, vol=10.0, spread=5.0):
    """Buat candle berurutan dari daftar close (open = close sebelumnya)."""
    step = INTERVAL_MS[interval]
    out, prev = [], closes[0]
    for i, c in enumerate(closes):
        o = prev
        out.append(Candle("BTCUSDT", interval, start + i * step, o,
                          max(o, c) + spread, min(o, c) - spread, c, vol,
                          start + (i + 1) * step - 1, 10, "rest"))
        prev = c
    return out
