from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable

import websockets

from ..models import Trade

log = logging.getLogger("binance.ws")


def parse_trade(raw: str | bytes) -> Trade | None:
    d = json.loads(raw)
    if d.get("e") != "trade":
        return None
    return Trade(trade_id=int(d["t"]), price=float(d["p"]), qty=float(d["q"]),
                 ts=int(d["T"]), is_buyer_maker=bool(d["m"]))


class TradeStream:
    """WebSocket @trade dengan auto-reconnect (exponential backoff) dan reconnect terjadwal.
    Binance memutus koneksi sekitar 24 jam, jadi kita reconnect sendiri lebih awal."""

    def __init__(self, ws_base: str, symbol: str, on_trade: Callable[[Trade], None],
                 on_connect: Callable[[], Awaitable[None]] | None = None,
                 reconnect_after_sec: int = 23 * 3600) -> None:
        self.url = f"{ws_base.rstrip('/')}/ws/{symbol.lower()}@trade"
        self.on_trade = on_trade
        self.on_connect = on_connect
        self.reconnect_after_sec = reconnect_after_sec
        self.reconnects = 0

    async def run(self) -> None:
        backoff = 1.0
        while True:
            try:
                async with websockets.connect(self.url, ping_interval=20, ping_timeout=20,
                                              max_queue=4096) as ws:
                    log.info("WS terhubung: %s", self.url)
                    backoff = 1.0
                    if self.on_connect:
                        await self.on_connect()
                    try:
                        async with asyncio.timeout(self.reconnect_after_sec):
                            async for raw in ws:
                                t = parse_trade(raw)
                                if t:
                                    self.on_trade(t)
                    except TimeoutError:
                        log.info("Reconnect terjadwal")
                self.reconnects += 1
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                self.reconnects += 1
                log.warning("WS putus (%s). Reconnect dalam %.0fs", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
