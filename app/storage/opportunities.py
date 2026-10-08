"""Perpanjangan schema SQLite untuk peluang analisis (bukan order)."""
from __future__ import annotations

import json

OPPORTUNITY_SCHEMA = """
CREATE TABLE IF NOT EXISTS opportunities (
    signal_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    horizon TEXT NOT NULL,
    pattern TEXT,
    strategy TEXT,
    version TEXT,
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    status TEXT NOT NULL,
    entry_low REAL,
    entry_high REAL,
    entry_method TEXT,
    tp1 REAL, tp2 REAL, tp3 REAL, tp4 REAL,
    tp_method TEXT,
    stop_loss REAL,
    stop_method TEXT,
    trend_value REAL,
    trend_period INTEGER,
    trend_type TEXT,
    trend_method TEXT,
    risk_reward REAL,
    prob_estimate REAL,
    prob_definition TEXT,
    prob_samples INTEGER,
    prob_ci_low REAL,
    prob_ci_high REAL,
    supporting TEXT,
    conflicting TEXT,
    data_quality TEXT,
    liquidity TEXT,
    fee_bps REAL,
    slippage_bps REAL
);
"""

_OPP_COLS = (
    "signal_id, symbol, side, horizon, pattern, strategy, version, "
    "created_at, expires_at, status, "
    "entry_low, entry_high, entry_method, "
    "tp1, tp2, tp3, tp4, tp_method, "
    "stop_loss, stop_method, "
    "trend_value, trend_period, trend_type, trend_method, "
    "risk_reward, "
    "prob_estimate, prob_definition, prob_samples, prob_ci_low, prob_ci_high, "
    "supporting, conflicting, "
    "data_quality, liquidity, fee_bps, slippage_bps"
)
_PH = "(" + ",".join(["?"] * 36) + ")"
_INSERT = f"INSERT OR REPLACE INTO opportunities ({_OPP_COLS}) VALUES {_PH}"


def ensure_opportunity_schema(store) -> None:
    """Tambahkan tabel opportunities jika belum ada (non-breaking)."""
    store._conn.executescript(OPPORTUNITY_SCHEMA)
    store._conn.commit()


def save_opportunity(store, opp) -> None:
    with store._lock:
        tl = opp.trend_line or {}
        pc = opp.prob_ci
        store._conn.execute(_INSERT, (
            opp.signal_id, opp.symbol, opp.side, opp.horizon,
            opp.pattern, opp.pattern, opp.version,
            opp.created_at, opp.expires_at, opp.status,
            opp.entry_zone[0], opp.entry_zone[1], opp.entry_zone_method,
            opp.tp1, opp.tp2, opp.tp3, opp.tp4, opp.tp_method,
            opp.stop_loss, opp.stop_method,
            tl.get("value"), tl.get("period"), tl.get("type"), opp.trend_method,
            opp.risk_reward,
            opp.prob_estimate, opp.prob_definition, opp.prob_samples,
            pc[0] if pc else None, pc[1] if pc else None,
            json.dumps(opp.supporting), json.dumps(opp.conflicting),
            opp.data_quality, opp.liquidity, opp.fee_bps, opp.slippage_bps,
        ))
        store._conn.commit()


def list_opportunities(store, limit: int = 100,
                      symbol: str | None = None,
                      side: str | None = None,
                      horizon: str | None = None,
                      status: str | None = None) -> list[dict]:
    q = "SELECT * FROM opportunities WHERE 1=1"
    args: list = []
    if symbol:
        q += " AND symbol=?"; args.append(symbol)
    if side:
        q += " AND side=?"; args.append(side)
    if horizon:
        q += " AND horizon=?"; args.append(horizon)
    if status:
        q += " AND status=?"; args.append(status)
    q += " ORDER BY created_at DESC LIMIT ?"
    args.append(limit)
    with store._lock:
        rows = store._conn.execute(q, args).fetchall()
    out: list[dict] = []
    for r in rows:
        d = dict(r)
        d["entry_zone"] = [d.pop("entry_low"), d.pop("entry_high")]
        ci_lo, ci_hi = d.pop("prob_ci_low"), d.pop("prob_ci_high")
        d["prob_ci"] = [ci_lo, ci_hi] if (ci_lo is not None and ci_hi is not None) else None
        d["trend_line"] = {
            "value": d.pop("trend_value"),
            "period": d.pop("trend_period"),
            "type": d.pop("trend_type"),
        }
        try:
            d["supporting"] = json.loads(d["supporting"]) if d.get("supporting") else []
        except (json.JSONDecodeError, TypeError):
            d["supporting"] = []
        try:
            d["conflicting"] = json.loads(d["conflicting"]) if d.get("conflicting") else []
        except (json.JSONDecodeError, TypeError):
            d["conflicting"] = []
        out.append(d)
    return out


__all__ = ["OPPORTUNITY_SCHEMA", "ensure_opportunity_schema",
           "save_opportunity", "list_opportunities"]
