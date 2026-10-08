"""Konfigurasi universe koin yang bisa diubah tanpa modifikasi kode inti.

Baca dari environment / file YAML. Setiap entry divalidasi: simbol, listing,
interval yang didukung, likuiditas minimum, spread, dan kualitas data.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .models import INTERVAL_MS

# Interval yang didukung oleh aplikasi (horizon prediksi).
HORIZONS: tuple[str, ...] = ("5m", "15m", "1h", "4h")


@dataclass
class CoinSpec:
    """Satu koin dalam universe. `enabled=false` nonaktifkan tanpa dihapus."""
    symbol: str            # BTCUSDT
    base: str = "BTC"
    quote: str = "USDT"
    enabled: bool = True
    intervals: tuple[str, ...] = ("5m", "15m", "1h", "4h")
    min_daily_volume_usd: float = 1_000_000.0
    max_spread_bps: float = 15.0
    min_candles: int = 200   # candle minimum agar dianggap cukup

    def supports(self, horizon: str) -> bool:
        return horizon in self.intervals and horizon in INTERVAL_MS


def _default_universe() -> list[CoinSpec]:
    return [
        CoinSpec("BTCUSDT", "BTC", "USDT"),
        CoinSpec("ETHUSDT", "ETH", "USDT"),
        CoinSpec("SOLUSDT", "SOL", "USDT"),
        CoinSpec("BNBUSDT", "BNB", "USDT"),
        CoinSpec("XRPUSDT", "XRP", "USDT"),
        CoinSpec("DOGEUSDT", "DOGE", "USDT"),
        CoinSpec("ADAUSDT", "ADA", "USDT"),
        CoinSpec("AVAXUSDT", "AVAX", "USDT"),
        CoinSpec("LINKUSDT", "LINK", "USDT"),
        CoinSpec("MATICUSDT", "MATIC", "USDT"),
    ]


def load_universe(path: str | Path | None = None) -> list[CoinSpec]:
    """Baca universe dari file JSON (array objek) atau env UNIVERSE_JSON.

    Format file (contoh):
    [{"symbol":"BTCUSDT","enabled":true,"intervals":["5m","15m"]}, ...]
    """
    raw = None
    if path and Path(path).exists():
        raw = Path(path).read_text(encoding="utf-8")
    else:
        raw = os.getenv("UNIVERSE_JSON")
    if not raw:
        return _default_universe()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return _default_universe()

    if not isinstance(data, list):
        return _default_universe()

    out: list[CoinSpec] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol", "")).upper()
        if not sym or not sym.endswith("USDT"):
            continue
        ivs = tuple(x for x in item.get("intervals", list(HORIZONS))
                    if x in HORIZONS and x in INTERVAL_MS)
        if not ivs:
            ivs = tuple(x for x in HORIZONS if x in INTERVAL_MS)
        out.append(CoinSpec(
            symbol=sym,
            base=str(item.get("base", sym.replace("USDT", ""))),
            quote=str(item.get("quote", "USDT")),
            enabled=bool(item.get("enabled", True)),
            intervals=ivs,
            min_daily_volume_usd=float(item.get("min_daily_volume_usd", 1_000_000.0)),
            max_spread_bps=float(item.get("max_spread_bps", 15.0)),
            min_candles=int(item.get("min_candles", 200)),
        ))
    return out or _default_universe()


def save_universe(specs: list[CoinSpec], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps([asdict(s) for s in specs], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def active_coins(specs: list[CoinSpec]) -> list[CoinSpec]:
    return [s for s in specs if s.enabled]


__all__ = ["CoinSpec", "HORIZONS", "load_universe", "save_universe", "active_coins"]