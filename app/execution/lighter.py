from __future__ import annotations

import asyncio
import logging
import time

import httpx

from ..models import OrderIntent, OrderResult, Position
from .base import ExecutionVenue

log = logging.getLogger("lighter")

_DEFAULT_URL = "https://mainnet.zklighter.elliot.ai"
_TESTNET_URL = "https://testnet.zklighter.elliot.ai"
# TxType (untuk validasi/debug), bukan dipakai di signing
_EXPIRY_28D_MS = 28 * 24 * 3600 * 1000


class LighterMarket:
    def __init__(self, raw: dict) -> None:
        self.symbol = raw["symbol"]
        self.market_id = int(raw["market_id"])
        self.size_decimals = int(raw["size_decimals"])
        self.price_decimals = int(raw["price_decimals"])
        self.min_base_amount = float(raw["min_base_amount"])
        self.min_quote_amount = float(raw["min_quote_amount"])
        self.taker_fee = float(raw["taker_fee"])
        self.mark_price = float(raw["mark_price"])
        self.index_price = float(raw["index_price"])
        self.last_trade_price = float(raw["last_trade_price"])

    @property
    def price_tick(self) -> float:
        return 1.0 / (10 ** self.price_decimals)

    @property
    def size_tick(self) -> float:
        return 1.0 / (10 ** self.size_decimals)


class LighterVenue(ExecutionVenue):
    """Adaptor Lighter (perp DEX). Masuk via lighter-sdk (SignerClient) dengan native
    signer; presisi tiap pasar di-fetch dari orderBookDetails agar integer price/size
    selalu tepat. Entry + SL + TP dikirim sekali lewat grouped order (OTO) agar terikat.
    """

    name = "lighter"

    def __init__(self, url: str, account_index: int, api_key_index: int, api_key: str,
                 symbol: str = "BTC", slippage_bps: float = 20.0,
                 monitor_interval: int = 10, client=None, tx_req=None) -> None:
        super().__init__()
        self._url = url.rstrip("/")
        self._account_index = int(account_index)
        self._api_key_index = int(api_key_index)
        self._api_key = api_key
        self._symbol = symbol.upper()
        self._slippage = slippage_bps
        self._monitor_interval = int(monitor_interval)
        self._override_client = client
        self._override_txreq = tx_req
        self._client = None
        self._http = httpx.AsyncClient(base_url=self._url, timeout=10.0)
        self._market: LighterMarket | None = None
        self._position: Position | None = None
        self._entry_value_usd: float | None = None
        self._last_close_price: float | None = None

    async def close(self) -> None:
        await self._http.aclose()

    def _get_client(self):
        import lighter
        if self._client is None:
            c = self._override_client
            if c is None:
                c = lighter.SignerClient(url=self._url, account_index=self._account_index,
                                         api_private_keys={self._api_key_index: self._api_key})
            self._client = c
        return self._client

    def _get_txreq(self):
        if self._override_txreq is not None:
            return self._override_txreq
        from lighter.signer_client import CreateOrderTxReq
        return CreateOrderTxReq

    async def _load_markets(self) -> None:
        r = await self._http.get("/api/v1/orderBookDetails", params={"filter": "perp"})
        r.raise_for_status()
        data = r.json()
        m: dict[str, LighterMarket] = {}
        for ob in data.get("order_book_details", []):
            if ob.get("status") != "active" or ob.get("market_type") != "perp":
                continue
            sym = ob["symbol"].upper()
            if sym == "USD":
                continue
            m[sym] = LighterMarket(ob)
        if self._symbol not in m:
            raise RuntimeError(f"Lighter market tidak ditemukan: {self._symbol}")
        self._market = m[self._symbol]
        log.info("Lighter market %s id=%d size_dec=%d price_dec=%d taker_fee=%s",
                 self._symbol, self._market.market_id, self._market.size_decimals,
                 self._market.price_decimals, self._market.taker_fee)

    async def _ensure_market(self) -> LighterMarket:
        if self._market is None:
            await self._load_markets()
        assert self._market is not None
        return self._market

    # ---- kuantisasi integer (wire value) ----
    def _price_int(self, px: float) -> int:
        m = self._market
        return int(round(px * 10 ** m.price_decimals))

    def _qty_int(self, q: float) -> int:
        m = self._market
        return int(round(q * 10 ** m.size_decimals))

    def _price(self, pi: int) -> float:
        return pi / 10 ** self._market.price_decimals

    def _qty(self, qi: int) -> float:
        return qi / 10 ** self._market.size_decimals

    def _cid(self, seed: str, leg: int) -> int:
        import hashlib
        h = hashlib.blake2b(seed.encode(), digest_size=6).hexdigest()
        return (int(h, 16) + leg) % (2 ** 48)

    def _expiry_ms(self) -> int:
        return int(time.time() * 1000) + _EXPIRY_28D_MS

    def _on_position_closed(self) -> None:
        pass

    async def get_price(self) -> float | None:
        m = await self._ensure_market()
        return m.mark_price

    async def get_position(self) -> Position | None:
        m = await self._ensure_market()
        r = await self._http.get(f"/api/v1/account",
                                 params={"by": "index", "value": self._account_index,
                                         "active_only": "false"})
        if r.status_code != 200:
            log.warning("Lighter account snapshot gagal: %s", r.status_code)
            return None
        body = r.json()
        accounts = body.get("accounts") or body.get("account") or []
        if isinstance(accounts, dict):
            positions = accounts.get("positions", [])
        else:
            positions = []
            for a in accounts:
                positions.extend(a.get("positions", []))
        for p in positions:
            if int(p.get("market_id")) == m.market_id:
                sign = int(p.get("sign", 0))
                if sign == 0:
                    self._position = None
                    return None
                qty = float(p["position"])
                entry = float(p["avg_entry_price"])
                side = "LONG" if sign > 0 else "SHORT"
                pos = Position(symbol=m.symbol, side=side, qty=qty, entry=entry,
                               stop=0.0, take_profit=0.0)
                self._position = pos
                return pos
        self._position = None
        return None

    async def _best_price_scaled(self, is_ask: bool):
        """Kembalikan (best_int, levels) — best = ask untuk beli, bid untuk jual.
        Degrade ke mark_price bila orderbook tidak tersedia."""
        m = await self._ensure_market()
        try:
            client = self._get_client()
            best = await client.get_best_price(m.market_id, is_ask)
            ob = await client.order_api.order_book_orders(m.market_id, 100)
            levels = ob.asks if not is_ask else ob.bids
            return best, levels, m
        except Exception as e:  # noqa: BLE001
            log.warning("orderbook tidak tersedia (%s); pakai mark_price", e)
            mark_int = self._price_int(m.mark_price)
            return mark_int, [], m

    def _depth_ok(self, levels, qty_int: int, best_int: int, is_ask: bool,
                  worst_int: int, m: LighterMarket) -> tuple[bool, int]:
        """Cek buku cukup untuk mengisi qty_int dalam batas worst_int.
        Mengembalikan (ok, worst_seen)."""
        if not levels:
            return True, worst_int
        filled = 0
        worst = best_int
        for lv in levels:
            try:
                px = int(round(float(lv.price) * 10 ** m.price_decimals))
                sz = int(round(float(lv.remaining_base_amount) * 10 ** m.size_decimals))
            except (TypeError, ValueError):
                continue
            if sz <= 0:
                continue
            take = min(sz, qty_int - filled)
            filled += take
            if is_ask:
                worst = min(worst, px)  # penjualan: harga terendah terukur
            else:
                worst = max(worst, px)  # pembelian: harga tertinggi terukur
            if filled >= qty_int:
                break
        if filled < qty_int:
            return False, worst
        if is_ask:
            return worst >= worst_int, worst
        return worst <= worst_int, worst

    async def place_order(self, intent: OrderIntent) -> OrderResult:
        m = await self._ensure_market()
        client = self._get_client()
        TxReq = self._get_txreq()
        is_ask = intent.side == "SELL"
        buy = intent.side == "BUY"
        qty_int = self._qty_int(intent.qty)
        if qty_int < 1 or qty_int < self._qty_int(m.min_base_amount):
            return OrderResult(intent.client_order_id, "REJECTED", reason="qty_below_min")

        best_int, levels, _ = await self._best_price_scaled(is_ask)
        worst_int = int(round(best_int * (1 + (self._slippage / 1e4 if buy else -self._slippage / 1e4))))
        ok, _worst = self._depth_ok(levels, qty_int, best_int, is_ask, worst_int, m)
        if not ok:
            return OrderResult(intent.client_order_id, "REJECTED", reason="slippage_exceeded")

        entry_price_int = self._price_int(self._price(worst_int))
        stop_int = self._price_int(intent.stop_price)
        tp_int = self._price_int(intent.take_profit)
        # buffer kecil agar SL/TP tidak cancel akibat gap berlebihan
        sl_price = int(round(stop_int * (0.98 if buy else 1.02)))
        tp_price = int(round(tp_int * (1.02 if buy else 0.98)))

        def leg(leg_id, base, price, is_ask_l, otype, tif, reduce, trigger, expiry):
            return TxReq(MarketIndex=m.market_id, ClientOrderIndex=self._cid(intent.client_order_id, leg_id),
                         BaseAmount=base, Price=price, IsAsk=int(is_ask_l), Type=otype,
                         TimeInForce=tif, ReduceOnly=int(reduce), TriggerPrice=trigger,
                         OrderExpiry=expiry)

        orders = [
            leg(0, qty_int, entry_price_int, is_ask, 1, 0, False, 0, 0),            # entry market IOC
            leg(1, qty_int, sl_price, is_ask, 2, 0, True, stop_int, self._expiry_ms()),   # stop-loss market
            leg(2, qty_int, tp_price, is_ask, 4, 0, True, tp_int, self._expiry_ms()),     # take-profit market
        ]
        tx, resp, err = await client.create_grouped_orders(1, orders, api_key_index=self._api_key_index)
        if err:
            log.error("Lighter grouped order gagal: %s", err)
            return OrderResult(intent.client_order_id, "REJECTED", reason=f"lighter:{err}")
        code = getattr(resp, "code", 200)
        if resp is None or code != 200:
            msg = getattr(resp, "message", "grouped_order_rejected") if resp is not None else "no_response"
            return OrderResult(intent.client_order_id, "REJECTED", reason=f"lighter:{code}:{msg}")

        avg = self._price(worst_int) if buy else self._price(worst_int)
        tx_hash = getattr(resp, "tx_hash", "") or ""
        self._last_close_price = avg
        return OrderResult(intent.client_order_id, "FILLED", intent.qty, avg, reason=str(tx_hash))

    async def close_position(self, reason: str = "manual") -> OrderResult | None:
        m = await self._ensure_market()
        pos = self._position or await self.get_position()
        if pos is None:
            return None
        qty_int = self._qty_int(pos.qty)
        close_side_ask = pos.side == "LONG"  # jual untuk menutup long
        best_int, _levels, _m = await self._best_price_scaled(close_side_ask)
        worst_int = int(round(best_int * (1 - (self._slippage / 1e4 if close_side_ask else -self._slippage / 1e4))))
        client = self._get_client()
        cid = self._cid(f"close-{reason}-{pos.entry}", 0)
        tx, resp, err = await client.create_order(m.market_id, cid, qty_int,
                                                   worst_int, close_side_ask, 1, 0, reduce_only=True,
                                                   order_expiry=0, api_key_index=self._api_key_index)
        if err or (resp is not None and getattr(resp, "code", 200) != 200):
            return OrderResult(f"close-{reason}", "REJECTED", reason=str(err or "close_failed"))
        self._position = None
        return OrderResult(f"close-{reason}", "FILLED", pos.qty, self._price(worst_int), reason=reason)

    async def monitor(self) -> None:
        """Polling posisi; deteksi close -> hitung realized PnL -> fire on_position_closed.
        Polling sederhana agar tidak bergantung pada WS private auth."""
        await self._ensure_market()
        while True:
            await asyncio.sleep(self._monitor_interval)
            try:
                prev = self._position
                cur = await self.get_position()
                if prev is not None and cur is None:
                    price = self._last_close_price or (await self.get_price())
                    if self._entry_value_usd is not None and price is not None:
                        direction = 1 if (prev.side == "LONG") else -1
                        exit_value = price * prev.qty * direction
                        entry_value = self._entry_value_usd * direction
                        pnl = exit_value - entry_value
                        if self.on_position_closed:
                            self.on_position_closed(pnl, "exchange_close")
                if cur is not None and self._position is None:
                    self._entry_value_usd = cur.entry * cur.qty
                self._last_close_price = (await self.get_price()) if self._position is not None else self._last_close_price
            except Exception as e:  # noqa: BLE001
                log.warning("monitor poll gagal: %s", e)
