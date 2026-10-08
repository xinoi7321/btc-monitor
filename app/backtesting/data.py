"""Memuat dan memvalidasi candle historis. Tidak ada pengisian gap secara diam-diam."""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field

from ..models import INTERVAL_MS, Candle
from ..storage.sqlite_store import SqliteStore


class BacktestDataError(ValueError):
    """Data tidak layak dipakai (kosong, terlalu banyak gap, rentang tidak cukup)."""


@dataclass
class DataQuality:
    interval: str
    n_raw: int = 0
    n_clean: int = 0
    duplicates: int = 0
    conflicting_duplicates: int = 0
    out_of_order: int = 0
    invalid: int = 0  # OHLC tidak masuk akal / harga <= 0 / NaN / tidak sejajar interval
    gaps: list[dict] = field(default_factory=list)  # {after_open_time, next_open_time, missing}
    missing_candles: int = 0
    first_open: int | None = None
    last_open: int | None = None

    @property
    def gap_fraction(self) -> float:
        total = self.n_clean + self.missing_candles
        return self.missing_candles / total if total else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["gap_fraction"] = round(self.gap_fraction, 6)
        return d


def _valid(c: Candle, step: int) -> bool:
    vals = (c.open, c.high, c.low, c.close, c.volume)
    if any(isinstance(v, float) and (math.isnan(v) or math.isinf(v)) for v in vals):
        return False
    if min(c.open, c.high, c.low, c.close) <= 0 or c.volume < 0:
        return False
    if c.high < max(c.open, c.close) or c.low > min(c.open, c.close) or c.high < c.low:
        return False
    return c.open_time % step == 0


def check_candles(candles: list[Candle], interval: str) -> tuple[list[Candle], DataQuality]:
    """Bersihkan dan audit. Aturan (didokumentasikan di README):
      * duplikat open_time -> simpan kemunculan PERTAMA, hitung; bila isinya beda dihitung 'conflicting'
      * tidak berurutan   -> diurutkan naik, dihitung sebagai out_of_order
      * candle tidak valid -> dibuang (jadi gap), dihitung
      * gap               -> TIDAK diisi; dicatat. Runner meratakan posisi dan melewati sinyal di sekitarnya
    """
    step = INTERVAL_MS[interval]
    q = DataQuality(interval=interval, n_raw=len(candles))
    seen: dict[int, Candle] = {}
    prev_open: int | None = None
    for c in candles:
        if prev_open is not None and c.open_time < prev_open:
            q.out_of_order += 1
        prev_open = c.open_time
        if c.open_time in seen:
            q.duplicates += 1
            o = seen[c.open_time]
            if (o.open, o.high, o.low, o.close, o.volume) != (c.open, c.high, c.low, c.close, c.volume):
                q.conflicting_duplicates += 1
            continue
        seen[c.open_time] = c
    clean: list[Candle] = []
    for t in sorted(seen):
        if _valid(seen[t], step):
            clean.append(seen[t])
        else:
            q.invalid += 1
    q.n_clean = len(clean)
    for a, b in zip(clean[:-1], clean[1:]):
        if b.open_time - a.open_time > step:
            missing = (b.open_time - a.open_time) // step - 1
            q.gaps.append({"after_open_time": a.open_time, "next_open_time": b.open_time, "missing": missing})
            q.missing_candles += missing
    if clean:
        q.first_open, q.last_open = clean[0].open_time, clean[-1].open_time
    return clean, q


def load_candles(store: SqliteStore, symbol: str, interval: str, start_ms: int | None,
                 end_ms: int | None) -> tuple[list[Candle], DataQuality]:
    """Baca candle dari SQLite aplikasi pada [start_ms, end_ms) lalu audit."""
    if interval not in INTERVAL_MS:
        raise BacktestDataError(f"Interval tidak didukung: {interval}")
    raw = store.get_candles_range(symbol, interval, start_ms, end_ms)
    clean, q = check_candles(raw, interval)
    if not clean:
        n, a, b = store.candle_span(symbol, interval)
        raise BacktestDataError(
            f"Tidak ada candle {symbol} {interval} pada rentang yang diminta "
            f"(isi database: {n} candle, open_time {a}..{b}). "
            f"Isi dulu dengan: python -m app.backtesting fetch --symbol {symbol} --interval {interval} --days N")
    return clean, q


def enforce_gap_policy(q: DataQuality, max_gap_fraction: float, allow_gaps: bool) -> None:
    if q.gap_fraction > max_gap_fraction and not allow_gaps:
        raise BacktestDataError(
            f"Gap candle {q.gap_fraction:.2%} ({q.missing_candles} hilang, {len(q.gaps)} gap) melebihi batas "
            f"{max_gap_fraction:.2%}. Perbaiki data (fetch ulang) atau jalankan dengan --allow-gaps "
            f"(posisi diratakan di tiap gap dan sinyal dilewati sampai 40 candle kontigu terkumpul).")


def fingerprint(candles: list[Candle]) -> str:
    """Hash isi candle (waktu + OHLCV) agar hasil bisa dilacak ke data persisnya."""
    h = hashlib.sha256()
    for c in candles:
        h.update(f"{c.open_time}|{c.open!r}|{c.high!r}|{c.low!r}|{c.close!r}|{c.volume!r}\n".encode())
    return h.hexdigest()[:16]
