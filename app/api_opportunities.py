"""Endpoint API untuk peluang analisis (bukan order)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from .multi_engine import MultiSymbolEngine
from .storage.sqlite_store import SqliteStore
from .ml.ensemble import EnsembleSelector, EnsembleConfig


def get_opportunities(engine: MultiSymbolEngine, store: SqliteStore,
                      limit: int = 100, symbol: str | None = None,
                      side: str | None = None, horizon: str | None = None,
                      status: str | None = None) -> list[dict]:
    """Kembalikan peluang dari engine (live) atau store (historis)."""
    live = [o.to_dict() for o in engine.opportunities
            if (symbol is None or o.symbol == symbol)
            and (side is None or o.side == side)
            and (horizon is None or o.horizon == horizon)
            and (status is None or o.status == status)]
    if live:
        return live[:limit]
    return store.list_opportunities(limit=limit, symbol=symbol, side=side,
                                    horizon=horizon, status=status)


def get_opportunity_detail(engine: MultiSymbolEngine, store: SqliteStore,
                           signal_id: str) -> dict | None:
    for o in engine.opportunities:
        if o.signal_id == signal_id:
            return o.to_dict()
    rows = store.list_opportunities(limit=1000)
    for r in rows:
        if r["signal_id"] == signal_id:
            return r
    return None


def get_model_comparison(store: SqliteStore, symbol: str | None = None,
                         horizon: str | None = None) -> list[dict]:
    """Bandingkan performa model per simbol/horizon dari store."""
    # Query opportunities dengan model/strategy info
    # TODO: implementasi query yang lebih efisien
    opps = store.list_opportunities(limit=5000, symbol=symbol, horizon=horizon)
    
    # Group by model/strategy
    from collections import defaultdict
    model_stats = defaultdict(lambda: {
        "count": 0, "avg_prob": 0.0, "avg_rr": 0.0,
        "wins": 0, "total": 0, "horizons": set()
    })
    
    for o in opps:
        key = f"{o.get('pattern', 'unknown')}_{o.get('version', '0')}"
        model_stats[key]["count"] += 1
        model_stats[key]["avg_prob"] += o.get("prob_estimate", 0) or 0
        model_stats[key]["avg_rr"] += o.get("risk_reward", 0) or 0
        model_stats[key]["horizons"].add(o.get("horizon", ""))
        # Note: actual win/loss would need outcome tracking
        if o.get("status") == "hit_tp":
            model_stats[key]["wins"] += 1
        if o.get("status") in ("hit_tp", "hit_sl", "expired"):
            model_stats[key]["total"] += 1
    
    result = []
    for model, stats in model_stats.items():
        if stats["count"] > 0:
            stats["avg_prob"] /= stats["count"]
            stats["avg_rr"] /= stats["count"]
            stats["win_rate"] = stats["wins"] / stats["total"] if stats["total"] > 0 else None
            stats["horizons"] = list(stats["horizons"])
            result.append({"model": model, **stats})
    
    return sorted(result, key=lambda x: x["count"], reverse=True)


def get_ensemble_info() -> dict:
    """Info ensemble configuration."""
    # This would be loaded from saved config
    return {
        "best_models": {},
        "model_weights": {},
        "selection_method": "walkforward_log_loss",
        "last_updated": None,
    }


def build_router(engine: MultiSymbolEngine, store: SqliteStore) -> APIRouter:
    """Buat router API yang self-contained (tidak bergantung state modul global)."""
    router = APIRouter(prefix="/api/opportunities", tags=["opportunities"])
    store.ensure_opportunity_schema()

    @router.get("")
    async def list_opp(
        limit: int = Query(100, ge=1, le=1000),
        symbol: str | None = None,
        side: str | None = None,
        horizon: str | None = None,
        status: str | None = None,
    ) -> list[dict]:
        return get_opportunities(engine, store, limit, symbol, side, horizon, status)

    @router.get("/data-quality")
    async def data_quality() -> dict:
        """Kembalikan info data quality & likuiditas per (koin, horizon)."""
        return engine.data_quality

    @router.get("/model-comparison")
    async def model_comparison(
        symbol: str | None = None,
        horizon: str | None = None,
    ) -> list[dict]:
        """Bandingkan performa model/strategy."""
        return get_model_comparison(store, symbol, horizon)

    @router.get("/ensemble-info")
    async def ensemble_info() -> dict:
        """Informasi konfigurasi ensemble."""
        return get_ensemble_info()

    @router.post("/refresh", dependencies=[])
    async def refresh() -> dict:
        """Trigger scan manual (memicu fetch data + evaluasi ulang)."""
        import asyncio
        try:
            opps = await asyncio.wait_for(engine.scan(), timeout=120)
            return {"status": "ok", "opportunities": len(opps)}
        except Exception as e:  # noqa: BLE001
            return {"status": "error", "message": str(e)}

    @router.get("/{signal_id}")
    async def detail(signal_id: str) -> dict:
        d = get_opportunity_detail(engine, store, signal_id)
        if d is None:
            raise HTTPException(404, "Peluang tidak ditemukan")
        return d

    return router


__all__ = ["build_router", "get_opportunities", "get_opportunity_detail",
           "get_model_comparison", "get_ensemble_info"]
