from fastapi.testclient import TestClient

from app.config import Settings
from app.engine import Engine
from app.ingestion.binance_ws import parse_trade
from app.main import create_app
from app.storage.sqlite_store import SqliteStore
from tests.helpers import make_candles


def _client(token="rahasia"):
    s = Settings(intervals=("1m",), db_path=":memory:", api_token=token)
    eng = Engine(s, store=SqliteStore(":memory:"))
    eng.store.upsert_candles(make_candles([100, 101, 102]))
    return TestClient(create_app(s, eng, start_engine=False)), eng


def test_endpoints_and_auth():
    c, eng = _client()
    assert c.get("/").status_code == 200
    assert c.get("/api/status").json()["venue"] == "paper"
    assert len(c.get("/api/candles?interval=1m").json()) == 3
    assert c.get("/api/position").json() is None
    assert c.post("/api/kill").status_code == 401
    assert c.post("/api/kill", headers={"x-api-token": "rahasia"}).status_code == 200
    assert eng.state.kill_switch
    c.post("/api/resume", headers={"x-api-token": "rahasia"})
    assert not eng.state.kill_switch


def test_controls_disabled_without_token():
    c, _ = _client(token="")
    assert c.post("/api/kill").status_code == 503


def test_parse_trade():
    raw = '{"e":"trade","E":1,"s":"BTCUSDT","t":12345,"p":"67000.10","q":"0.002","T":1700000000123,"m":true}'
    t = parse_trade(raw)
    assert (t.trade_id, t.price, t.qty, t.ts, t.is_buyer_maker) == (12345, 67000.10, 0.002, 1700000000123, True)
    assert parse_trade('{"result":null,"id":1}') is None
