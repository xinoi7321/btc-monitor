"""Uji TradeStream terhadap server WebSocket lokal palsu, termasuk reconnect setelah putus."""
import asyncio
import json

from websockets.asyncio.server import serve

from app.ingestion.binance_ws import TradeStream


def msg(i):
    return json.dumps({"e": "trade", "t": i, "p": "100.0", "q": "1", "T": 1_700_000_000_000 + i, "m": False})


def test_stream_receives_and_reconnects():
    got, connects = [], []

    async def handler(ws):
        n = len(connects)
        connects.append(n)
        base = n * 10
        for i in range(1, 4):
            await ws.send(msg(base + i))
        if n == 0:
            await ws.close()  # paksa putus -> harus reconnect
        else:
            await asyncio.sleep(1)

    async def go():
        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            st = TradeStream(f"ws://127.0.0.1:{port}", "BTCUSDT", lambda t: got.append(t.trade_id))
            task = asyncio.create_task(st.run())
            for _ in range(60):
                await asyncio.sleep(0.1)
                if len(got) >= 6:
                    break
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return st

    st = asyncio.run(go())
    assert got == [1, 2, 3, 11, 12, 13]
    assert st.reconnects >= 1
