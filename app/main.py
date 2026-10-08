from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from .config import Settings
from .engine import Engine
from .models import INTERVAL_MS
from .multi_engine import MultiSymbolEngine
from .storage.sqlite_store import SqliteStore
from .universe import load_universe

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

STATIC = Path(__file__).parent / "static"


def create_app(settings: Settings | None = None, engine: Engine | None = None,
                multi_engine: MultiSymbolEngine | None = None,
                start_engine: bool = True,
                scan_interval_sec: int = 300,
                model_dir: str = "models") -> FastAPI:
    s = settings or Settings.from_env()
    eng = engine or Engine(s)

    # Engine multi-symbol (opsional, untuk analisis peluang)
    store = eng.store
    m_eng = multi_engine or MultiSymbolEngine(s, store=store, model_dir=model_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_engine:
            await eng.start()
            # Load ML models for active symbols
            m_eng.load_models()
            # Scan awal peluang multi-koin (non-blocking)
            try:
                await m_eng.scan()
            except Exception:
                logging.exception("Scan awal multi-engine gagal")
            asyncio.create_task(_scan_loop(m_eng, scan_interval_sec))
        yield
        if start_engine:
            await eng.stop()
        await m_eng.close()

    app = FastAPI(title="BTC Monitor", lifespan=lifespan)
    app.state.engine = eng
    app.state.multi_engine = m_eng

    def require_token(x_api_token: str = Header(default="")) -> None:
        if not s.api_token:
            raise HTTPException(503, "API_TOKEN belum diset; endpoint kontrol dinonaktifkan")
        if x_api_token != s.api_token:
            raise HTTPException(401, "token salah")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def status() -> dict:
        st = eng.state
        age = st.feed_age_sec()
        return {
            "symbol": s.symbol,
            "venue": eng.venue.name,
            "last_price": st.last_price,
            "feed_age_sec": None if age is None else round(age, 2),
            "latency_ms": st.last_latency_ms,
            "ws_reconnects": eng.stream.reconnects,
            "late_trades": {iv: a.late_trades for iv, a in eng.aggs.items()},
            "kill_switch": st.kill_switch,
            "kill_reason": st.kill_reason,
            "daily_pnl": round(eng.manager.daily_pnl, 2),
            "realized_total": round(eng.manager.realized_total, 2),
            "counters": st.counters,
            "intervals": list(s.intervals),
            "universe": [c.symbol for c in load_universe() if c.enabled],
            "opportunities_count": len(m_eng.opportunities),
            "last_scan_ms": m_eng.last_scan_ms,
        }

    @app.get("/api/candles")
    def candles(symbol: str = None, interval: str = "1m", limit: int = 300) -> list[dict]:
        sym = symbol or s.symbol
        if interval not in INTERVAL_MS:
            raise HTTPException(400, "interval tidak valid")
        rows = eng.store.get_candles(sym, interval, min(limit, 1000))
        return [{"time": c.open_time // 1000, "open": c.open, "high": c.high, "low": c.low,
                 "close": c.close, "volume": c.volume} for c in rows]

    @app.get("/api/position")
    async def position() -> dict | None:
        p = await eng.venue.get_position()
        return None if p is None else asdict(p)

    @app.get("/api/signals")
    def signals(limit: int = 30) -> list[dict]:
        return eng.store.list_signals(min(limit, 200))

    @app.get("/api/orders")
    def orders(limit: int = 30) -> list[dict]:
        return eng.store.list_orders(min(limit, 200))

    @app.get("/api/ticker")
    async def ticker(symbol: str | None = None) -> dict:
        """24h ticker statistik dari Binance untuk simbol utama (atau simbol yang diminta)."""
        sym = (symbol or s.symbol).upper()
        try:
            return await eng.rest.ticker24hr(sym)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"Binance ticker gagal: {e}")

    @app.get("/api/stream")
    async def stream():
        """SSE: push status real-time (harga, feed age, reconnects, scan, peluang)."""
        async def event_stream():
            while True:
                try:
                    st = eng.state
                    age = st.feed_age_sec()
                    payload = {
                        "last_price": st.last_price,
                        "feed_age_sec": None if age is None else round(age, 2),
                        "latency_ms": st.last_latency_ms,
                        "ws_reconnects": eng.stream.reconnects,
                        "kill_switch": st.kill_switch,
                        "kill_reason": st.kill_reason,
                        "daily_pnl": round(eng.manager.daily_pnl, 2),
                        "realized_total": round(eng.manager.realized_total, 2),
                        "counters": st.counters,
                        "opportunities_count": len(m_eng.opportunities),
                        "last_scan_ms": m_eng.last_scan_ms,
                        "universe_count": len([c for c in load_universe() if c.enabled]),
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                except asyncio.CancelledError:
                    raise
                except Exception:
                    yield "data: " + json.dumps({"error": True}) + "\n\n"
                await asyncio.sleep(5)
        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/api/kill", dependencies=[Depends(require_token)])
    def kill() -> dict:
        eng.state.engage_kill("manual")
        return {"kill_switch": True}

    @app.post("/api/resume", dependencies=[Depends(require_token)])
    def resume() -> dict:
        eng.state.release_kill()
        return {"kill_switch": False}

    @app.post("/api/close-position", dependencies=[Depends(require_token)])
    async def close_position() -> dict:
        r = await eng.venue.close_position("manual")
        return {"closed": r is not None}

    # ---- Peluang analisis ----
    from .api_opportunities import build_router
    opp_router = build_router(m_eng, store)
    app.include_router(opp_router)

    return app


async def _scan_loop(engine: MultiSymbolEngine, interval_sec: int) -> None:
    while True:
        await asyncio.sleep(interval_sec)
        try:
            await engine.scan()
        except Exception:
            logging.exception("Scan loop gagal")


if __name__ == "__main__":
    cfg = Settings.from_env()
    uvicorn.run("app.main:create_app", factory=True, host=cfg.host, port=cfg.port)