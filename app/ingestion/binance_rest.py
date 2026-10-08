from __future__ import annotations

import asyncio
import logging

import httpx

from ..models import INTERVAL_MS, Candle, now_ms

log = logging.getLogger("binance.rest")


class BinanceRest:
    def __init__(self, base_url: str, client: httpx.AsyncClient | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=10.0)

    async def close(self) -> None:
        await self._client.aclose()

    async def _get(self, path: str, params: dict) -> list:
        delay = 1.0
        for attempt in range(6):
            try:
                r = await self._client.get(self.base_url + path, params=params)
                if r.status_code in (418, 429):
                    wait = float(r.headers.get("Retry-After", delay))
                    log.warning("Rate limit (%s), tunggu %.1fs", r.status_code, wait)
                    await asyncio.sleep(wait)
                    delay = min(delay * 2, 60)
                    continue
                r.raise_for_status()
                return r.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                log.warning("REST gagal (%s), percobaan %d", e, attempt + 1)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError(f"REST {path} gagal setelah beberapa percobaan")

    async def klines(self, symbol: str, interval: str, start_time: int | None = None,
                     end_time: int | None = None, limit: int = 1000) -> list[Candle]:
        params: dict = {"symbol": symbol, "interval": interval, "limit": limit}
        if start_time is not None:
            params["startTime"] = start_time
        if end_time is not None:
            params["endTime"] = end_time
        rows = await self._get("/api/v3/klines", params)
        return [
            Candle(symbol, interval, int(r[0]), float(r[1]), float(r[2]), float(r[3]),
                   float(r[4]), float(r[5]), int(r[6]), int(r[8]), "rest")
            for r in rows
        ]

    async def ticker24hr(self, symbol: str) -> dict:
        """Statistik 24h dari Binance REST (priceChange, priceChangePercent, highPrice, lowPrice, volume, dsb)."""
        return await self._get("/api/v3/ticker/24hr", {"symbol": symbol})

    async def ticker_price(self, symbol: str) -> float:
        """Harga terkini dari Binance REST."""
        r = await self._get("/api/v3/ticker/price", {"symbol": symbol})
        return float(r["price"])

    async def backfill(self, symbol: str, interval: str, start_time: int,
                       end_time: int | None = None) -> list[Candle]:
        """Ambil klines berpaginasi (maks 1000/request). Hanya mengembalikan candle yang sudah closed."""
        step = INTERVAL_MS[interval]
        out: list[Candle] = []
        cursor = start_time
        while True:
            batch = await self.klines(symbol, interval, start_time=cursor, end_time=end_time, limit=1000)
            if not batch:
                break
            out.extend(batch)
            cursor = batch[-1].open_time + step
            if len(batch) < 1000:
                break
        t = now_ms()
        return [c for c in out if c.close_time < t]
