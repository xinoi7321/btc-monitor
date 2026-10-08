from __future__ import annotations

from ..config import Settings
from .base import ExecutionVenue
from .paper import PaperVenue


def build_venue(s: Settings) -> ExecutionVenue:
    if s.execution_mode == "paper":
        return PaperVenue(s.paper_slippage_bps, s.paper_fee_bps)
    if s.execution_mode == "lighter":
        if not s.allow_live:
            raise RuntimeError("EXECUTION_MODE=lighter butuh ALLOW_LIVE=true (pengaman sengaja).")
        from .lighter import LighterVenue, _DEFAULT_URL, _TESTNET_URL

        url = s.lighter_url or (_TESTNET_URL if s.lighter_testnet else _DEFAULT_URL)
        return LighterVenue(
            url=url,
            account_index=s.lighter_account_index,
            api_key_index=s.lighter_api_key_index,
            api_key=s.lighter_api_key,
            symbol=s.lighter_symbol,
            slippage_bps=s.lighter_slippage_bps,
            monitor_interval=s.lighter_monitor_interval,
        )
    raise ValueError(f"EXECUTION_MODE tidak dikenal: {s.execution_mode}")
