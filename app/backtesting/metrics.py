"""Metrik backtest. Definisi + keterbatasan ada di DEFINITIONS (ikut disimpan di hasil JSON)."""
from __future__ import annotations

import random

from .venue import TradeRecord

DEFINITIONS = {
    "net_return_pct": "(ekuitas akhir - modal awal) / modal awal x 100, setelah fee dan slippage. Posisi "
                      "terbuka di akhir data diratakan dengan biaya. Tidak di-annualisasi; tidak "
                      "memperhitungkan funding perp.",
    "n_trades": "Jumlah trade yang tertutup. Di bawah ~30 trade, semua metrik di bawah ini sangat bising.",
    "win_rate": "Porsi trade dengan net_pnl > 0 (setelah biaya). Tidak berarti apa-apa tanpa ukuran "
                "rata-rata menang/kalah (win rate tinggi bisa tetap rugi).",
    "profit_factor": "Total laba kotor / total rugi kotor (per trade, setelah biaya). null bila tidak ada "
                     "trade rugi atau tidak ada trade. Tidak stabil pada sampel kecil.",
    "expectancy_per_trade": "Rata-rata net_pnl per trade (USD). expectancy_ci95 = interval bootstrap 95% "
                            "(2000 resample, seed tetap) -- bila mencakup 0, tidak bisa dibedakan dari nol.",
    "max_drawdown_pct": "Penurunan terbesar dari puncak ekuitas, diukur dari ekuitas mark-to-market di close "
                        "tiap candle (termasuk modal awal sebagai puncak awal). Menyepelekan drawdown "
                        "intra-candle.",
    "fees_total": "Total fee entry + exit (USD) sesuai fee_bps.",
    "slippage_total": "Biaya slippage eksplisit (USD) = selisih harga fill vs harga acuan x qty. Sudah "
                      "terkandung dalam net_pnl; dilaporkan terpisah hanya agar terlihat.",
    "gross_pnl_before_costs": "net_pnl + fees_total + slippage_total = hasil seandainya fill sempurna tanpa "
                              "biaya. Selisihnya dengan net_pnl adalah 'pajak' friksi.",
    "avg_exposure_pct": "Rata-rata (notional posisi / ekuitas) di semua candle (0 saat flat).",
    "time_in_market_pct": "Porsi candle dengan posisi terbuka.",
}


def _bootstrap_ci(xs: list[float], n_boot: int = 2000, seed: int = 12345) -> list[float] | None:
    if len(xs) < 5:
        return None
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot) - 1], 4)]


def compute_metrics(initial: float, trades: list[TradeRecord], curve: list[tuple[int, float]],
                    exposure: list[float]) -> dict:
    pnls = [t.net_pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    net = sum(pnls)
    fees = sum(t.fees for t in trades)
    slip = sum(t.slippage for t in trades)
    peak, dd = initial, 0.0
    for _, eq in curve:
        peak = max(peak, eq)
        dd = max(dd, peak - eq)
    # persentase drawdown dihitung terhadap puncak berjalan saat drawdown terjadi
    peak2, best_pct = initial, 0.0
    for _, eq in curve:
        peak2 = max(peak2, eq)
        if peak2 > 0:
            best_pct = max(best_pct, (peak2 - eq) / peak2 * 100)
    gross_loss = -sum(losses)
    exp_mean = (net / len(pnls)) if pnls else None
    return {
        "initial_equity": round(initial, 2),
        "final_equity": round(initial + net, 2),
        "net_pnl": round(net, 2),
        "net_return_pct": round(net / initial * 100, 4) if initial else None,
        "n_trades": len(pnls),
        "n_wins": len(wins),
        "n_losses": len(losses),
        "win_rate": round(len(wins) / len(pnls), 4) if pnls else None,
        "profit_factor": round(sum(wins) / gross_loss, 4) if gross_loss > 0 else None,
        "avg_win": round(sum(wins) / len(wins), 4) if wins else None,
        "avg_loss": round(sum(losses) / len(losses), 4) if losses else None,
        "expectancy_per_trade": round(exp_mean, 4) if exp_mean is not None else None,
        "expectancy_ci95": _bootstrap_ci(pnls),
        "max_drawdown_usd": round(dd, 2),
        "max_drawdown_pct": round(best_pct, 4),
        "fees_total": round(fees, 4),
        "slippage_total": round(slip, 4),
        "gross_pnl_before_costs": round(net + fees + slip, 4),
        "avg_exposure_pct": round(sum(exposure) / len(exposure) * 100, 4) if exposure else 0.0,
        "time_in_market_pct": round(sum(1 for e in exposure if e > 0) / len(exposure) * 100, 4) if exposure else 0.0,
        "exit_reasons": {r: sum(1 for t in trades if t.reason == r) for r in sorted({t.reason for t in trades})},
        "bars": len(curve),
    }
