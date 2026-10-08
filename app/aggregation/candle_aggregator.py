from __future__ import annotations

from ..models import INTERVAL_MS, Candle, Trade


class CandleAggregator:
    """Membangun candle OHLCV dari stream trade untuk satu interval.

    - Trade dengan id <= id terakhir dibuang (duplikat/out-of-order).
    - Trade untuk bucket yang sudah ditutup dihitung sebagai `late_trades`
      (candle tersebut nanti dikoreksi oleh reconciler REST).
    """

    def __init__(self, symbol: str, interval: str, flush_grace_ms: int = 2000) -> None:
        self.symbol = symbol
        self.interval = interval
        self.ms = INTERVAL_MS[interval]
        self.flush_grace_ms = flush_grace_ms
        self.current: Candle | None = None
        self.last_trade_id = -1
        self.late_trades = 0
        self.dup_trades = 0
        self.last_closed_bucket = -1

    def _bucket(self, ts: int) -> int:
        return ts - (ts % self.ms)

    def _new(self, t: Trade, bucket: int) -> Candle:
        return Candle(self.symbol, self.interval, bucket, t.price, t.price, t.price, t.price,
                      t.qty, bucket + self.ms - 1, 1, "ws")

    def on_trade(self, t: Trade) -> list[Candle]:
        if t.trade_id <= self.last_trade_id:
            self.dup_trades += 1
            return []
        self.last_trade_id = t.trade_id
        bucket = self._bucket(t.ts)
        closed: list[Candle] = []

        if bucket <= self.last_closed_bucket:
            self.late_trades += 1
            return closed

        if self.current is None:
            self.current = self._new(t, bucket)
            return closed

        if bucket < self.current.open_time:
            self.late_trades += 1
            return closed

        if bucket > self.current.open_time:
            self.last_closed_bucket = self.current.open_time
            closed.append(self.current)
            self.current = self._new(t, bucket)
            return closed

        c = self.current
        c.high = max(c.high, t.price)
        c.low = min(c.low, t.price)
        c.close = t.price
        c.volume += t.qty
        c.trades += 1
        return closed

    def flush(self, now_ms: int) -> list[Candle]:
        """Tutup candle berjalan jika waktunya sudah lewat (untuk market sepi).
        Pastikan jam server sinkron (NTP)."""
        c = self.current
        if c is not None and now_ms >= c.open_time + self.ms + self.flush_grace_ms:
            self.last_closed_bucket = c.open_time
            self.current = None
            return [c]
        return []
