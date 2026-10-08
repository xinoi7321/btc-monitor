"""Uji LighterVenue secara OFFLINE lewat fake signer. Tak butuh network, tak butuh SDK,
jadi selalu hijau di CI. Matematika kuantisasi + grouping order yang divalidasi di sini."""
import asyncio

import pytest

from app.execution.lighter import LighterVenue, LighterMarket
from app.models import OrderIntent, OrderResult, Position


BTC_RAW = {
    "symbol": "BTC", "market_id": 1, "market_type": "perp", "status": "active",
    "size_decimals": 5, "price_decimals": 1, "min_base_amount": "0.00007",
    "min_quote_amount": "10.000000", "taker_fee": "0.0000", "maker_fee": "0.0000",
    "multiplier": "1.000000000000000000", "quote_multiplier": 1,
    "mark_price": "85547.7", "index_price": "85582.8", "last_trade_price": "85551.5",
}


class FakeLevel:
    def __init__(self, price, size):
        self.price = price
        self.remaining_base_amount = size


class FakeBook:
    def __init__(self, asks=None, bids=None):
        self.asks = asks or []
        self.bids = bids or []


class FakeResp:
    def __init__(self, code=200, tx_hash="0xtx", message=""):
        self.code = code
        self.tx_hash = tx_hash
        self.message = message


class FakeOrderApi:
    def __init__(self, book):
        self.book = book

    async def order_book_orders(self, market_id, depth):
        return self.book


class FakeSigner:
    def __init__(self, book, grouped=(None, None, None), order=(None, None, None)):
        self.order_api = FakeOrderApi(book)
        self._g = grouped
        self._o = order
        self.grouped_calls = []
        self.order_calls = []

    async def get_best_price(self, market_id, is_ask):
        # is_ask True = jual -> pakai bid; False = beli -> pakai ask
        lv = self.order_api.book.bids[0] if is_ask else self.order_api.book.asks[0]
        return int(round(float(lv.price) * 10))  # price_decimals=1

    async def create_grouped_orders(self, grouping_type, orders, api_key_index=None):
        self.grouped_calls.append((grouping_type, list(orders)))
        return self._g

    async def create_order(self, *a, **k):
        self.order_calls.append((a, k))
        return self._o


class FakeTxReq:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _venue(book, grouped=None, order=None):
    if grouped is None:
        grouped = (None, None, None)
    if order is None:
        order = (None, None, None)
    v = LighterVenue("https://testnet.zklighter.elliot.ai", 4, 4, "k" * 80,
                     symbol="BTC", slippage_bps=20.0,
                     client=FakeSigner(book, grouped, order), tx_req=FakeTxReq)
    v._market = LighterMarket(BTC_RAW)
    return v, v._override_client


def run(coro):
    return asyncio.run(coro)


# ---- kuantisasi ----
def test_quantization_round_trip():
    v = _venue(FakeBook())[0]
    assert v._qty_int(0.001) == 100          # 0.001 * 1e5
    assert v._qty(v._qty_int(0.001)) == 0.001
    assert v._price_int(85547.7) == 855477   # 85547.7 * 10
    assert v._price(855477) == 85547.7


def test_qty_below_min_rejected():
    v, cli = _venue(FakeBook(asks=[FakeLevel("85500.0", "0.01")],
                              bids=[FakeLevel("85490.0", "0.01")]))
    intent = OrderIntent("id", "BTC", "BUY", 0.00001, 85500, 85000, 86000, "sig-1")
    res = run(v.place_order(intent))
    assert res.status == "REJECTED" and res.reason == "qty_below_min"
    assert cli.grouped_calls == []            # tak kirim order sama sekali


# ---- entry + SL + TP grouping (FILLED) ----
def test_place_order_grouped_entry_sl_tp():
    asks = [FakeLevel("85500.0", "0.002"), FakeLevel("85560.0", "0.005")]
    bids = [FakeLevel("85490.0", "0.002")]
    v, cli = _venue(FakeBook(asks=asks, bids=bids), grouped=(None, FakeResp(code=200, tx_hash="0xabc"), None))
    intent = OrderIntent("bm-ord1", "BTC", "BUY", 0.001, 85500.0, 85000.0, 87000.0, "sig-1")
    res = run(v.place_order(intent))
    assert res.status == "FILLED"
    assert res.filled_qty == pytest.approx(0.001)
    assert res.reason == "0xabc"
    assert len(cli.grouped_calls) == 1
    grouping, orders = cli.grouped_calls[0]
    assert grouping == 1                       # OTO
    assert len(orders) == 3
    entry, sl, tp = orders
    assert entry.Type == 1 and entry.IsAsk == 0 and entry.ReduceOnly == 0
    assert entry.TriggerPrice == 0 and entry.OrderExpiry == 0
    assert sl.Type == 2 and sl.ReduceOnly == 1 and sl.TriggerPrice > 0   # stop-loss
    assert tp.Type == 4 and tp.ReduceOnly == 1 and tp.TriggerPrice > 0    # take-profit
    assert sl.ClientOrderIndex != tp.ClientOrderIndex != entry.ClientOrderIndex


def test_place_order_rejected_on_slippage():
    # kedalaman tak cukup untuk 0.001 BTC
    v, cli = _venue(FakeBook(asks=[FakeLevel("85500.0", "0.0001")],
                              bids=[FakeLevel("85490.0", "0.0001")]))
    intent = OrderIntent("id2", "BTC", "BUY", 0.001, 85500.0, 85000.0, 87000.0, "sig-2")
    res = run(v.place_order(intent))
    assert res.status == "REJECTED" and res.reason == "slippage_exceeded"
    assert cli.grouped_calls == []


def test_close_position_long():
    bids = [FakeLevel("85490.0", "0.01")]
    v, cli = _venue(FakeBook(asks=[FakeLevel("85500.0", "0.01")], bids=bids),
                    order=(None, FakeResp(code=200), None))
    v._position = Position("BTC", "LONG", 0.001, 85500.0, 0.0, 0.0)
    res = run(v.close_position("manual"))
    assert res is not None and res.status == "FILLED"
    assert res.filled_qty == pytest.approx(0.001)
    a, k = cli.order_calls[0]
    # is_ask=True (jual) untuk menutup long, reduce_only paksa
    assert a[4] is True and k["reduce_only"] is True


def test_get_price_uses_mark():
    v = _venue(FakeBook())[0]
    assert run(v.get_price()) == 85547.7


def test_get_position_mapped_from_snapshot(monkeypatch):
    import json
    from unittest.mock import AsyncMock
    v = _venue(FakeBook())[0]
    v._market = LighterMarket(BTC_RAW)
    async def fake_get(path, params=None):
        class R:
            status_code = 200
            def json(self_):
                return {"accounts": [{"positions": [
                    {"market_id": 1, "symbol": "BTC", "sign": 1,
                     "position": "0.02500", "avg_entry_price": "85000.00"}
                ]}]}
        return R()
    monkeypatch.setattr(v._http, "get", fake_get)
    pos = run(v.get_position())
    assert pos is not None and pos.side == "LONG" and pos.qty == 0.025
    assert pos.entry == 85000.0
