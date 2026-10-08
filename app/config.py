from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from .models import INTERVAL_MS


def _b(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _f(name: str, default: str) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: str) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    # --- identity / single-symbol (legacy Engine masih pakai ini) ---
    symbol: str = "BTCUSDT"
    intervals: tuple[str, ...] = ("1m", "5m")

    # --- multi-coin universe ---
    universe_path: str = ""               # path JSON; kosong = baca UNIVERSE_JSON env / default
    scan_interval_sec: int = 300          # berapa sering MultiSymbolEngine.scan() dijalankan
    data_fresh_sec: int = 20              # candle lebih tua dari ini dianggap stale untuk sinyal live
    horizon_backfill: tuple[int, ...] = (500, 500, 500, 500)  # 5m,15m,1h,4h — candle yang di-backfill per horizon

    # --- koneksi ---
    rest_base: str = "https://data-api.binance.vision"
    ws_base: str = "wss://stream.binance.com:9443"
    backfill_candles: int = 1500
    reconcile_sec: int = 60
    feed_stale_sec: int = 20
    db_path: str = "data/btc.db"

    # --- execution ---
    execution_mode: str = "paper"
    allow_live: bool = False

    lighter_url: str = ""
    lighter_testnet: bool = False
    lighter_account_index: int = 0
    lighter_api_key_index: int = 0
    lighter_api_key: str = ""
    lighter_symbol: str = "BTC"
    lighter_slippage_bps: float = 20.0
    lighter_monitor_interval: int = 10

    # --- risk ---
    equity_usd: float = 1000.0
    risk_per_trade_pct: float = 0.5
    atr_stop_mult: float = 1.5
    rr_ratio: float = 2.0
    max_notional_usd: float = 500.0
    max_daily_loss_usd: float = 30.0
    cooldown_sec: int = 300
    max_deviation_bps: float = 15.0
    qty_step: float = 0.0001
    min_qty: float = 0.0002

    # --- signal / opportunity ---
    min_confidence: float = 0.6
    signal_ttl_sec: int = 30
    opportunity_ttl_sec: int = 600          # 10 menit; peluang analisis kadaluarsa
    min_rr: float = 1.5                    # risk/reward minimum agar ditampilkan
    trend_filter: bool = True
    trend_lookback: int = 20
    volume_gate: bool = True
    min_volume_zscore: float = 0.0
    entry_confirm: bool = True

    # --- biaya (pakai untuk semua strategi) ---
    paper_slippage_bps: float = 1.0
    paper_fee_bps: float = 2.0

    # --- server ---
    host: str = "127.0.0.1"
    port: int = 8000
    api_token: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        intervals = tuple(x.strip() for x in os.getenv("INTERVALS", "1m,5m").split(",") if x.strip())
        for iv in intervals:
            if iv not in INTERVAL_MS:
                raise ValueError(f"Interval tidak didukung: {iv}. Pilih dari {list(INTERVAL_MS)}")
        hb = os.getenv("HORIZON_BACKFILL", "500,500,500,500").split(",")
        return cls(
            symbol=os.getenv("SYMBOL", "BTCUSDT").upper(),
            intervals=intervals,
            universe_path=os.getenv("UNIVERSE_PATH", ""),
            scan_interval_sec=_i("SCAN_INTERVAL_SEC", "300"),
            data_fresh_sec=_i("DATA_FRESH_SEC", "20"),
            horizon_backfill=tuple(int(x) for x in hb[:4]),
            rest_base=os.getenv("BINANCE_REST_BASE", cls.rest_base).rstrip("/"),
            ws_base=os.getenv("BINANCE_WS_BASE", cls.ws_base).rstrip("/"),
            backfill_candles=_i("BACKFILL_CANDLES", "1500"),
            reconcile_sec=_i("RECONCILE_SEC", "60"),
            feed_stale_sec=_i("FEED_STALE_SEC", "20"),
            db_path=os.getenv("DB_PATH", "data/btc.db"),
            execution_mode=os.getenv("EXECUTION_MODE", "paper").lower(),
            allow_live=_b("ALLOW_LIVE", "false"),
            lighter_url=os.getenv("LIGHTER_URL", ""),
            lighter_testnet=_b("LIGHTER_TESTNET", "false"),
            lighter_account_index=_i("LIGHTER_ACCOUNT_INDEX", "0"),
            lighter_api_key_index=_i("LIGHTER_API_KEY_INDEX", "0"),
            lighter_api_key=os.getenv("LIGHTER_API_KEY", ""),
            lighter_symbol=os.getenv("LIGHTER_SYMBOL", "BTC"),
            lighter_slippage_bps=_f("LIGHTER_SLIPPAGE_BPS", "20.0"),
            lighter_monitor_interval=_i("LIGHTER_MONITOR_INTERVAL", "10"),
            equity_usd=_f("EQUITY_USD", "1000"),
            risk_per_trade_pct=_f("RISK_PER_TRADE_PCT", "0.5"),
            atr_stop_mult=_f("ATR_STOP_MULT", "1.5"),
            rr_ratio=_f("RR_RATIO", "2.0"),
            max_notional_usd=_f("MAX_NOTIONAL_USD", "500"),
            max_daily_loss_usd=_f("MAX_DAILY_LOSS_USD", "30"),
            cooldown_sec=_i("COOLDOWN_SEC", "300"),
            max_deviation_bps=_f("MAX_DEVIATION_BPS", "15"),
            qty_step=_f("QTY_STEP", "0.0001"),
            min_qty=_f("MIN_QTY", "0.0002"),
            min_confidence=_f("MIN_CONFIDENCE", "0.6"),
            signal_ttl_sec=_i("SIGNAL_TTL_SEC", "30"),
            opportunity_ttl_sec=_i("OPPORTUNITY_TTL_SEC", "600"),
            min_rr=_f("MIN_RR", "1.5"),
            trend_filter=_b("TREND_FILTER", "true"),
            trend_lookback=_i("TREND_LOOKBACK", "20"),
            volume_gate=_b("VOLUME_GATE", "true"),
            min_volume_zscore=_f("MIN_VOLUME_ZSCORE", "0.0"),
            entry_confirm=_b("ENTRY_CONFIRM", "true"),
            paper_slippage_bps=_f("PAPER_SLIPPAGE_BPS", "1.0"),
            paper_fee_bps=_f("PAPER_FEE_BPS", "2.0"),
            host=os.getenv("HOST", "127.0.0.1"),
            port=_i("PORT", "8000"),
            api_token=os.getenv("API_TOKEN", ""),
        )
