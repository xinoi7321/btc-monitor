from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from ..models import Candle, OrderIntent, OrderResult, Signal

SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
    symbol TEXT NOT NULL, interval TEXT NOT NULL, open_time INTEGER NOT NULL,
    open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
    volume REAL NOT NULL, close_time INTEGER NOT NULL, trades INTEGER DEFAULT 0,
    source TEXT DEFAULT 'rest',
    PRIMARY KEY (symbol, interval, open_time)
);
CREATE TABLE IF NOT EXISTS signals (
    signal_id TEXT PRIMARY KEY, pattern TEXT, timeframe TEXT, side TEXT,
    confidence REAL, ref_price REAL, candle_ts INTEGER, atr REAL,
    created_at INTEGER, status TEXT
);
CREATE TABLE IF NOT EXISTS orders (
    client_order_id TEXT PRIMARY KEY, signal_id TEXT, symbol TEXT, side TEXT,
    qty REAL, ref_price REAL, stop_price REAL, take_profit REAL,
    created_at INTEGER, status TEXT, filled_qty REAL, avg_price REAL, reason TEXT
);
"""


class SqliteStore:
    """Storage sederhana. Antarmukanya sengaja kecil agar mudah diganti TimescaleDB nanti."""

    def __init__(self, path: str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(SCHEMA)

    # ---- candles ----
    def upsert_candles(self, candles: list[Candle]) -> None:
        if not candles:
            return
        rows = [
            (c.symbol, c.interval, c.open_time, c.open, c.high, c.low, c.close,
             c.volume, c.close_time, c.trades, c.source)
            for c in candles
        ]
        with self._lock:
            self._conn.executemany(
                """INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(symbol, interval, open_time) DO UPDATE SET
                   open=excluded.open, high=excluded.high, low=excluded.low,
                   close=excluded.close, volume=excluded.volume,
                   close_time=excluded.close_time, trades=excluded.trades,
                   source=excluded.source""",
                rows,
            )
            self._conn.commit()

    def last_open_time(self, symbol: str, interval: str) -> int | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT MAX(open_time) m FROM candles WHERE symbol=? AND interval=?",
                (symbol, interval),
            ).fetchone()
        return r["m"] if r and r["m"] is not None else None

    def get_candles(self, symbol: str, interval: str, limit: int = 500) -> list[Candle]:
        """Mengembalikan `limit` candle terbaru, urut naik (lama -> baru)."""
        with self._lock:
            rows = self._conn.execute(
                """SELECT * FROM (SELECT * FROM candles WHERE symbol=? AND interval=?
                   ORDER BY open_time DESC LIMIT ?) ORDER BY open_time ASC""",
                (symbol, interval, limit),
            ).fetchall()
        return [
            Candle(r["symbol"], r["interval"], r["open_time"], r["open"], r["high"], r["low"],
                   r["close"], r["volume"], r["close_time"], r["trades"], r["source"])
            for r in rows
        ]

    def get_candles_range(self, symbol: str, interval: str, start_ms: int | None = None,
                          end_ms: int | None = None) -> list[Candle]:
        """Candle dengan start_ms <= open_time < end_ms (None = tanpa batas), urut naik."""
        q = "SELECT * FROM candles WHERE symbol=? AND interval=?"
        args: list = [symbol, interval]
        if start_ms is not None:
            q += " AND open_time>=?"; args.append(start_ms)
        if end_ms is not None:
            q += " AND open_time<?"; args.append(end_ms)
        with self._lock:
            rows = self._conn.execute(q + " ORDER BY open_time ASC", args).fetchall()
        return [
            Candle(r["symbol"], r["interval"], r["open_time"], r["open"], r["high"], r["low"],
                   r["close"], r["volume"], r["close_time"], r["trades"], r["source"])
            for r in rows
        ]

    def candle_span(self, symbol: str, interval: str) -> tuple[int, int | None, int | None]:
        """(jumlah, open_time pertama, open_time terakhir) untuk satu simbol/interval."""
        with self._lock:
            r = self._conn.execute(
                "SELECT COUNT(*) n, MIN(open_time) a, MAX(open_time) b FROM candles "
                "WHERE symbol=? AND interval=?", (symbol, interval)).fetchone()
        return r["n"], r["a"], r["b"]

    # ---- signals ----
    def save_signal(self, s: Signal) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO signals VALUES (?,?,?,?,?,?,?,?,?,?)",
                (s.signal_id, s.pattern, s.timeframe, s.side, s.confidence, s.ref_price,
                 s.candle_ts, s.atr, s.created_at, s.status),
            )
            self._conn.commit()

    def update_signal_status(self, signal_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE signals SET status=? WHERE signal_id=?", (status, signal_id))
            self._conn.commit()

    def list_signals(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM signals ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- orders ----
    def save_order(self, i: OrderIntent, r: OrderResult) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (i.client_order_id, i.signal_id, i.symbol, i.side, i.qty, i.ref_price,
                 i.stop_price, i.take_profit, i.created_at, r.status, r.filled_qty,
                 r.avg_price, r.reason),
            )
            self._conn.commit()

    def list_orders(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM orders ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- opportunities (analisis, bukan order) ----
    def ensure_opportunity_schema(self) -> None:
        from .opportunities import OPPORTUNITY_SCHEMA
        with self._lock:
            self._conn.executescript(OPPORTUNITY_SCHEMA)
            self._conn.commit()

    def save_opportunity(self, opp) -> None:
        from .opportunities import save_opportunity as _save
        _save(self, opp)

    def list_opportunities(self, limit: int = 100, symbol: str | None = None,
                           side: str | None = None, horizon: str | None = None,
                           status: str | None = None) -> list[dict]:
        from .opportunities import list_opportunities as _list
        return _list(self, limit, symbol, side, horizon, status)
