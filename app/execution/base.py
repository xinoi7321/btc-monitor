from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

from ..models import OrderIntent, OrderResult, Position

# callback(pnl_usd, reason) dipanggil saat posisi tertutup
CloseCallback = Callable[[float, str], None]


class ExecutionVenue(ABC):
    name = "base"

    def __init__(self) -> None:
        self.on_position_closed: CloseCallback | None = None

    def on_price(self, price: float) -> None:  # noqa: B027 - hook opsional
        """Dipanggil tiap trade. Dipakai venue simulasi untuk mengecek SL/TP."""

    @abstractmethod
    async def place_order(self, intent: OrderIntent) -> OrderResult: ...

    @abstractmethod
    async def get_position(self) -> Position | None: ...

    @abstractmethod
    async def close_position(self, reason: str = "manual") -> OrderResult | None: ...

    @abstractmethod
    async def get_price(self) -> float | None: ...

    async def monitor(self) -> None:
        """Loop background opsional (mis. reconciles posisi async pada exchange).
        Venue stateless per default; override bila butuh polling."""
        import asyncio
        while True:
            await asyncio.sleep(3600)

