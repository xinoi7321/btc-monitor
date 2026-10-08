"""Engine multi-symbol: memindai semua koin dalam universe, tiap koin divaluasi
oleh model ML per horizon. Tidak ada yang mengirim order sungguhan.

Engine lama (app.engine.Engine) tetap ada untuk kompatibel mundur (BTC tunggal).
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from .config import Settings
from .ingestion.binance_rest import BinanceRest
from .ml.inference import MLInference
from .ml.targets import DEFAULT_TARGET_CONFIG
from .models import INTERVAL_MS, now_ms
from .prob_calibrator import ProbCalibrator
from .quality import DataQuality, LiquidityInfo, assess_liquidity, assess_quality
from .signals.strategy import SignalOpportunity, StrategyResult
from .storage.sqlite_store import SqliteStore
from .universe import HORIZONS, active_coins, CoinSpec, load_universe
from .levels import compute_levels

log = logging.getLogger("multi_engine")


class MultiSymbolEngine:
    """Memindai semua koin dalam universe, tiap koin divaluasi oleh model ML per horizon.

    Alur scan:
    1. Fetch candle terbaru untuk setiap (koin, horizon) dari REST Binance.
    2. Validasi kualitas data (freshness, gap, jumlah candle).
    3. Jalankan inferensi ML untuk prediksi probabilistik LONG/SHORT.
    4. Hitung likuiditas dari candle terbaru.
    5. Bangun SignalOpportunity dengan entry zone, TP, SL, trend line.
    6. Simpan opportunities yang lolos filter ke store.
    7. Satu koin/horizon gagal tidak menghentikan yang lain.
    """

    def __init__(self, settings: Settings | None = None,
                 rest: BinanceRest | None = None,
                 store: SqliteStore | None = None,
                 model_dir: str | Path = "models") -> None:
        self.s = settings or Settings.from_env()
        self.rest = rest or BinanceRest(self.s.rest_base)
        self.store = store or SqliteStore(self.s.db_path)
        self.store.ensure_opportunity_schema()
        self.universe = load_universe(Path(self.s.universe_path) if self.s.universe_path else None)
        self.active: list[CoinSpec] = active_coins(self.universe)

        # ML Inference engine
        self.ml_inference = MLInference(Path(model_dir), DEFAULT_TARGET_CONFIG)
        self.ml_loaded = False

        self.calibrator = ProbCalibrator("backtest_results")
        self.opportunities: list[SignalOpportunity] = []
        self.last_scan_ms: int = 0
        self.errors: dict[str, str] = {}
        self.data_quality: dict[str, dict] = {}

    async def close(self) -> None:
        await self.rest.close()

    def load_models(self) -> bool:
        """Load ML models. Dipanggil sekali di startup."""
        active_symbols = [c.symbol for c in self.active]
        self.ml_loaded = self.ml_inference.load(active_symbols)
        if self.ml_loaded:
            log.info("ML models loaded successfully")
        else:
            log.warning("No ML models found, falling back to pattern-based (if available)")
        return self.ml_loaded

    async def scan(self) -> list[SignalOpportunity]:
        """Pindaikan semua koin aktif. Satu koin gagal tidak menghentikan yang lain."""
        self.last_scan_ms = self._now()
        all_opp: list[SignalOpportunity] = []

        if not self.ml_loaded:
            self.load_models()

        tasks = [self._evaluate_symbol(coin) for coin in self.active]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for coin, res in zip(self.active, results):
            if isinstance(res, Exception):
                log.warning("Scan %s gagal: %s", coin.symbol, res)
                self.errors[coin.symbol] = str(res)
                continue
            for opp in res:
                self.store.save_opportunity(opp)
                all_opp.append(opp)
        self.opportunities = all_opp
        return all_opp

    async def _evaluate_symbol(self, coin: CoinSpec) -> list[SignalOpportunity]:
        """Evaluasi satu koin pada semua horizon yang didukung."""
        opps: list[SignalOpportunity] = []

        # Fetch candles untuk semua horizon dulu (parallel)
        candle_tasks = {}
        for horizon in coin.intervals:
            if horizon in HORIZONS:
                candle_tasks[horizon] = asyncio.create_task(self._fetch_symbol(coin, horizon))

        # Wait for all fetches
        candles_dict = {}
        quality_dict = {}
        liquidity_dict = {}
        for horizon, task in candle_tasks.items():
            try:
                candles = await task
                candles_dict[horizon] = candles

                # Validasi kualitas data
                step = INTERVAL_MS[horizon]
                fresh_sec = max(self.s.data_fresh_sec, step * 2)
                dq = assess_quality(candles, coin.symbol, horizon,
                                    min_candles=coin.min_candles, fresh_sec=fresh_sec)
                quality_dict[horizon] = "ok" if dq.fresh and not dq.gap and dq.candle_count >= coin.min_candles else "insufficient_data"
                if not dq.fresh:
                    quality_dict[horizon] = "stale"
                elif dq.gap:
                    quality_dict[horizon] = "gap"
                self.data_quality[f"{coin.symbol}/{horizon}"] = dq.to_dict()

                # Likuiditas
                li = assess_liquidity(candles[-20:], coin.symbol, horizon, coin.min_daily_volume_usd)
                liquidity_dict[horizon] = li.score

            except Exception as e:
                log.warning("Gagal fetch/validasi %s/%s: %s", coin.symbol, horizon, e)
                self.errors[f"{coin.symbol}/{horizon}"] = str(e)
                self.data_quality[f"{coin.symbol}/{horizon}"] = {
                    "data_quality": "error", "skipped": f"fetch_error: {e}"
                }

        # Run ML inference for all horizons
        if candles_dict:
            ml_results = self.ml_inference.predict_all_horizons(
                candles_dict, coin.symbol, quality_dict, liquidity_dict
            )

            for horizon, result in ml_results.items():
                opp = self._build_opportunity_from_ml(coin, horizon, result, candles_dict[horizon])
                if opp:
                    opps.append(opp)

        return opps

    def _build_opportunity_from_ml(self, coin: CoinSpec, horizon: str,
                                    ml_result, candles: list) -> SignalOpportunity | None:
        """Bangun SignalOpportunity dari hasil ML inference."""
        import uuid

        # Skip jika model tidak tersedia atau data tidak cukup
        if ml_result.skipped_reason:
            self.data_quality[f"{coin.symbol}/{horizon}"]["skipped"] = ml_result.skipped_reason
            self.data_quality[f"{coin.symbol}/{horizon}"]["data_quality"] = "insufficient_data"
            return None

        # Skip jika arah NEUTRAL atau NO_SIGNAL
        if ml_result.direction in ("NEUTRAL", "NO_SIGNAL"):
            self.data_quality[f"{coin.symbol}/{horizon}"]["skipped"] = \
                f"ML direction: {ml_result.direction} (prob_long={ml_result.prob_long_calibrated:.3f}, prob_short={ml_result.prob_short_calibrated:.3f})"
            return None

        # Compute levels menggunakan volatility model (bukan ATR)
        levels = compute_levels(candles, ml_result.direction, horizon, vol_model_type="ewma")

        # Risk/reward check
        if levels["risk_reward"] < self.s.min_rr:
            self.data_quality[f"{coin.symbol}/{horizon}"]["skipped"] = \
                f"RR {levels['risk_reward']:.2f} di bawah minimum {self.s.min_rr}"
            return None

        # Probability estimate
        from .probability import ProbEstimate
        prob_est = ProbEstimate(
            prob=ml_result.prob_long_calibrated if ml_result.direction == "LONG" else ml_result.prob_short_calibrated,
            definition=ml_result.target_definition,
            samples=ml_result.metadata.get("test_samples", 0) if hasattr(ml_result, 'metadata') else 0,
            ci_low=None, ci_high=None,
            calibrated=ml_result.model_status == "validated",
            method="lightgbm" if "lightgbm" in ml_result.model_version.lower() else "ml"
        )

        # Supporting/conflicting factors
        supporting = levels["supporting"] + [f"ML prob {ml_result.direction}={prob_est.prob:.2%}"]
        conflicting = levels["conflicting"]
        if ml_result.model_status == "experimental":
            conflicting.append("Model eksperimental (belum terkalibrasi penuh)")

        return SignalOpportunity(
            signal_id=uuid.uuid4().hex[:12],
            symbol=coin.symbol,
            side=ml_result.direction,
            horizon=horizon,
            pattern=f"ml_{ml_result.model_version}",
            version=ml_result.model_version,
            created_at=ml_result.timestamp_ms,
            expires_at=ml_result.timestamp_ms + self.s.opportunity_ttl_sec * 1000,
            status="active",
            entry_zone=levels["entry_zone"],
            entry_zone_method=levels["entry_method"],
            tp1=levels["tp1"], tp2=levels["tp2"], tp3=levels["tp3"], tp4=levels["tp4"],
            tp_method=levels["tp_method"],
            stop_loss=levels["stop_loss"],
            stop_method=levels["stop_method"],
            trend_line=levels["trend_line"],
            trend_method=levels["trend_method"],
            risk_reward=levels["risk_reward"],
            prob_estimate=prob_est.prob,
            prob_definition=prob_est.definition,
            prob_samples=prob_est.samples,
            prob_ci=(prob_est.ci_low, prob_est.ci_high) if prob_est.ci_low is not None and prob_est.ci_high is not None else None,
            supporting=supporting,
            conflicting=conflicting,
            data_quality=ml_result.data_quality,
            liquidity=ml_result.liquidity,
            fee_bps=self.s.paper_fee_bps,
            slippage_bps=self.s.paper_slippage_bps,
        )

    async def _fetch_symbol(self, coin: CoinSpec, horizon: str) -> list:
        """Fetch candle terbaru untuk satu (koin, horizon) dan upsert ke store.

        Hanya mengembalikan candle yang sudah tertutup. Rate limit & retry
        ditangani di BinanceRest. Jika data sudah ada & cukup fresh, gunakan
        cache store untuk mengurangi beban REST.
        """
        step = INTERVAL_MS[horizon]

        # Cek data existing di store
        existing = self.store.get_candles(coin.symbol, horizon, limit=2)
        now = now_ms()

        # Jika candle terakhir sudah fresh (< 1 candle usia), pakai store
        if existing and (now - existing[-1].close_time) < step:
            # Data masih fresh; ambil cukup dari store
            # Butuh cukup history untuk feature engineering (~200+ candles)
            needed = max(coin.min_candles + 100, 300)
            stored = self.store.get_candles(coin.symbol, horizon, limit=needed)
            if len(stored) >= 200:
                return stored

        # Fetch dari REST
        idx = HORIZONS.index(horizon)
        n_back = self.s.horizon_backfill[idx] if idx < len(self.s.horizon_backfill) else 500
        # Fetch lebih banyak untuk feature engineering
        n_back = max(n_back, 500)
        end_ms = now
        start_ms = end_ms - n_back * step
        candles = await self.rest.backfill(coin.symbol, horizon, start_ms, end_ms)
        self.store.upsert_candles(candles)
        return candles

    @staticmethod
    def _now() -> int:
        return int(time.time() * 1000)


__all__ = ["MultiSymbolEngine"]