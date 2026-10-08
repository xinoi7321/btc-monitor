"""Orkestrasi backtest: split kronologis -> jalankan Engine live (venue simulasi) -> baseline -> laporan."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import platform
import re
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from ..config import Settings
from ..engine import Engine
from ..models import INTERVAL_MS, Candle, simulated_clock
from ..patterns.engine import PatternEngine
from ..storage.sqlite_store import SqliteStore
from .data import (BacktestDataError, DataQuality, check_candles, enforce_gap_policy, fingerprint,
                   load_candles)
from .metrics import DEFINITIONS, compute_metrics
from .strategies import SmaCrossMatcher, buy_and_hold
from .venue import BacktestVenue, TradeRecord

# Jendela yang SUDAH dipakai memilih konfigurasi (scripts/sweep.py, README "Validasi edge").
# Konfigurasi sekarang (confirm, filter, confidence 0.7, z 0.5) dipilih sambil melihat jendela ini,
# jadi ia tidak lagi bersih sebagai data uji.
DEFAULT_TUNED_WINDOWS = [("2026-09-08T00:00:00Z", "2026-10-06T00:00:00Z", "scripts/sweep.py (HOLDOUT+RECENT)")]

STRATEGY_FILES = ["patterns/matchers.py", "patterns/engine.py", "patterns/features.py", "engine.py",
                  "orders/manager.py", "orders/risk.py", "execution/paper.py", "backtesting/venue.py",
                  "backtesting/strategies.py", "backtesting/runner.py", "backtesting/metrics.py"]

ASSUMPTIONS = {
    "decision_path": "Engine.handle_closed_candle (jalur yang sama dengan live): PatternEngine -> konfirmasi "
                     "next-bar (bila entry_confirm) -> OrderManager (sizing ATR, cooldown, batas rugi harian, "
                     "satu posisi, deviasi harga, batas notional).",
    "no_lookahead": "Candle dimasukkan satu per satu ke store; sinyal dihitung hanya dari candle yang sudah "
                    "close. Jam simulasi = waktu candle (cooldown/TTL/hari mengikuti data, bukan jam dinding).",
    "entry_fill": "next_open (default): terisi di OPEN candle sesudah sinyal/konfirmasi, +/- slippage. "
                  "signal_close: terisi di close candle sinyal (lebih optimis).",
    "exit_fill": "Semua exit (stop, take-profit, flatten) membayar slippage merugikan + fee. Stop yang "
                 "ditembus gap keluar di open (lebih buruk dari harga stop).",
    "same_candle_sl_tp": "Bila SL dan TP sama-sama tersentuh dalam satu candle, dianggap SL (kasus terburuk).",
    "costs": "fee_bps dikenakan di entry dan exit (taker). slippage_bps merugikan di semua fill. Funding perp, "
             "spread/kedalaman orderbook, dan kegagalan fill tidak dimodelkan.",
    "stop_tp_anchor": "Stop/TP dihitung OrderManager dari ref_price sinyal (bukan harga fill), persis seperti live. "
                      "Pada mode confirm, ref_price = open candle konfirmasi (perilaku live saat ini).",
    "gaps": "Gap candle tidak diisi. Di tiap gap: posisi diratakan di close terakhir sebelum gap (+ biaya), "
            "order/sinyal tertunda dibuang, evaluasi sinyal berhenti sampai 40 candle kontigu (guard PatternEngine).",
    "kill_switch": "Kill switch 'daily_loss_limit' (latched di live) dilepas otomatis di hari UTC berikutnya "
                   "(kill_resume=next_day) atau tidak pernah (never). Kill lain tetap latched.",
    "equity": "Ekuitas = modal awal + PnL terealisasi (compounding lewat OrderManager). Periode dev dan test "
              "dijalankan terpisah, masing-masing mulai dari modal awal.",
    "no_orders_real": "Tidak ada order nyata, tidak ada kredensial, tidak ada akses jaringan, LighterVenue tidak dimuat.",
}


def _norm_status(status: str) -> str:
    """'rejected:price_deviation:16.6bps' -> 'rejected:price_deviation' (agar bisa dihitung per alasan)."""
    return re.sub(r":-?[\d.]+bps$", "", status)


class _NoNetworkRest:
    async def backfill(self, *a, **k):
        raise RuntimeError("Backtest tidak boleh memakai jaringan")

    async def close(self) -> None:
        return None


class SimClock:
    def __init__(self) -> None:
        self.t = 0

    def __call__(self) -> int:
        return self.t


@dataclass
class BacktestConfig:
    symbol: str
    interval: str
    start_ms: int | None = None
    end_ms: int | None = None
    equity: float = 1000.0
    dev_frac: float = 0.6
    split_ms: int | None = None
    fee_bps: float | None = None
    slippage_bps: float | None = None
    fill_model: str = "next_open"
    warmup_bars: int = 100
    baseline_sma: int = 50
    max_gap_fraction: float = 0.005
    allow_gaps: bool = False
    kill_resume: str = "next_day"
    min_period_bars: int = 200
    tuned_windows: list[tuple[int, int, str]] = field(default_factory=list)


def parse_iso(s: str) -> int:
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return int(t.timestamp() * 1000)


def _day(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d")


def _iso(ms: int | None) -> str | None:
    return None if ms is None else dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def backtest_settings(settings: Settings, cfg: BacktestConfig) -> Settings:
    """Settings aman untuk backtest: paper saja, tanpa kredensial, tanpa penjaga yang hanya relevan di live."""
    return replace(
        settings, symbol=cfg.symbol, intervals=(cfg.interval,), db_path=":memory:",
        execution_mode="paper", allow_live=False,
        lighter_api_key="", lighter_url="", lighter_testnet=False,
        equity_usd=cfg.equity,
        paper_fee_bps=settings.paper_fee_bps if cfg.fee_bps is None else cfg.fee_bps,
        paper_slippage_bps=settings.paper_slippage_bps if cfg.slippage_bps is None else cfg.slippage_bps,
        feed_stale_sec=10 ** 9,  # feed live tidak ada di backtest; cooldown/limit rugi/TTL tetap aktif
    )


def split_candles(candles: list[Candle], dev_frac: float, split_ms: int | None) -> tuple[list[Candle], list[Candle]]:
    """Split KRONOLOGIS (tanpa shuffle). Periode uji = candle dengan open_time >= titik split."""
    if split_ms is not None:
        idx = next((i for i, c in enumerate(candles) if c.open_time >= split_ms), len(candles))
    else:
        if not 0.05 <= dev_frac <= 0.95:
            raise BacktestDataError("dev_frac harus di antara 0.05 dan 0.95")
        idx = int(len(candles) * dev_frac)
    return candles[:idx], candles[idx:]


# --------------------------------------------------------------------------- engine run
async def run_engine_period(s: Settings, cfg: BacktestConfig, candles: list[Candle], warmup: list[Candle],
                            variant: str) -> dict:
    """Satu periode lewat Engine live. variant: 'pattern' (strategi aplikasi) | 'sma_baseline'."""
    step = INTERVAL_MS[cfg.interval]
    venue = BacktestVenue(s.paper_slippage_bps, s.paper_fee_bps, cfg.fill_model)
    eng = Engine(s, rest=_NoNetworkRest(), store=SqliteStore(":memory:"), venue=venue)
    if variant == "sma_baseline":
        eng.patterns = PatternEngine(matchers=[SmaCrossMatcher(cfg.baseline_sma)], min_confidence=0.0,
                                     ttl_sec=s.signal_ttl_sec, trend_filter=False, volume_gate=False)
        eng.entry_confirm = False
    pp = eng.patterns
    effective = {"min_confidence": pp.min_confidence, "trend_filter": pp.trend_filter,
                 "trend_lookback": pp.trend_lookback, "volume_gate": pp.volume_gate,
                 "min_volume_zscore": pp.min_volume_zscore, "entry_confirm": eng.entry_confirm,
                 "matchers": [m.name for m in pp.matchers]}
    clock = SimClock()
    curve: list[tuple[int, float]] = []
    exposure: list[float] = []
    kill_events: list[dict] = []
    gaps_handled = 0
    kill_day: str | None = None
    with simulated_clock(clock):
        if warmup:
            eng.store.upsert_candles(warmup)  # hanya riwayat; tidak ada trading di warm-up
        prev = warmup[-1] if warmup else None
        for c in candles:
            if prev is not None and c.open_time - prev.open_time > step:
                clock.t = prev.close_time
                venue.flatten(prev.close, "gap_flatten", clock.t)
                eng._pending.pop(cfg.interval, None)  # sinyal menunggu konfirmasi tidak boleh melompati gap
                gaps_handled += 1
            clock.t = c.open_time
            venue.begin_candle(c)
            clock.t = c.close_time
            venue.on_candle(c)
            st = eng.state
            if st.kill_switch:
                if kill_day is None:
                    kill_day = _day(clock.t)
                    kill_events.append({"time": _iso(clock.t), "reason": st.kill_reason, "action": "engaged"})
                elif (st.kill_reason == "daily_loss_limit" and cfg.kill_resume == "next_day"
                      and _day(clock.t) != kill_day):
                    st.release_kill()
                    kill_events.append({"time": _iso(clock.t), "reason": "daily_loss_limit", "action": "released_next_day"})
                    kill_day = None
            else:
                kill_day = None
            st.touch_trade(c.close, clock.t)
            await eng.handle_closed_candle(c)
            eq = s.equity_usd + eng.manager.realized_total
            pos = venue.position
            exposure.append((pos.qty * c.close / eq) if (pos is not None and eq > 0) else 0.0)
            curve.append((c.close_time, eq + venue.unrealized(c.close)))
            prev = c
        if candles:
            clock.t = candles[-1].close_time
            cancelled = venue.pending is not None
            venue.flatten(candles[-1].close, "end_of_data", clock.t)
            if curve:
                curve[-1] = (curve[-1][0], s.equity_usd + eng.manager.realized_total)
        else:
            cancelled = False
    signals = eng.store.list_signals(10 ** 9)
    return {
        "variant": variant, "trades": venue.trades, "curve": curve, "exposure": exposure,
        "signals": signals, "signal_status": dict(sorted(Counter(_norm_status(x["status"]) for x in signals).items())),
        "kill_events": kill_events, "gaps_handled": gaps_handled, "effective_params": effective,
        "pending_cancelled_at_end": cancelled,
        "fees_total": venue.fees_total, "slippage_total": venue.slippage_total,
    }


# --------------------------------------------------------------------------- reproducibility
def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def strategy_version() -> dict:
    root = Path(__file__).resolve().parents[1]
    files, h = {}, hashlib.sha256()
    for rel in STRATEGY_FILES:
        p = root / rel
        d = _sha(p.read_bytes())[:12] if p.exists() else "missing"
        files[rel] = d
        h.update(f"{rel}:{d}\n".encode())
    return {"version": h.hexdigest()[:12], "files": files}


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                           timeout=3, cwd=Path(__file__).resolve().parents[2])
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def _safe_config(s: Settings) -> dict:
    d = asdict(s)
    return {k: v for k, v in d.items() if not k.startswith("lighter_") and k != "api_token"}


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), default=str)


# --------------------------------------------------------------------------- eval log (anti p-hacking)
def _eval_log_path(out_root: Path) -> Path:
    return out_root / "eval_log.jsonl"


def prior_configs_on_test(out_root: Path, window_key: str, config_hash: str) -> int:
    """Berapa konfigurasi BERBEDA yang sebelumnya sudah dievaluasi pada jendela uji yang sama."""
    p = _eval_log_path(out_root)
    if not p.exists():
        return 0
    seen = set()
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("window_key") == window_key and r.get("config_hash") != config_hash:
            seen.add(r["config_hash"])
    return len(seen)


def _append_eval_log(out_root: Path, rec: dict) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    with _eval_log_path(out_root).open("a") as f:
        f.write(json.dumps(rec) + "\n")


# --------------------------------------------------------------------------- main entry
def _write_trades(path: Path, trades: list[TradeRecord]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        cols = list(TradeRecord.__dataclass_fields__)
        w.writerow(cols)
        for t in trades:
            d = t.to_dict()
            w.writerow([d[c] for c in cols])


def _write_curve(path: Path, curve: list[tuple[int, float]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_utc", "equity_mtm"])
        for t, e in curve:
            w.writerow([_iso(t), round(e, 6)])


def _write_signals(path: Path, signals: list[dict]) -> None:
    if not signals:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(signals[0]))
        w.writeheader()
        w.writerows(signals)


async def run_backtest(settings: Settings, cfg: BacktestConfig, store: SqliteStore,
                       out_root: Path | None = None, argv: list[str] | None = None) -> dict:
    s = backtest_settings(settings, cfg)
    step = INTERVAL_MS[cfg.interval]
    candles, quality = load_candles(store, cfg.symbol, cfg.interval, cfg.start_ms, cfg.end_ms)
    enforce_gap_policy(quality, cfg.max_gap_fraction, cfg.allow_gaps)
    dev, test = split_candles(candles, cfg.dev_frac, cfg.split_ms)
    for name, part in (("dev", dev), ("test", test)):
        if len(part) < cfg.min_period_bars:
            raise BacktestDataError(f"Periode {name} hanya {len(part)} candle (minimal {cfg.min_period_bars}). "
                                    f"Tambah data atau ubah --dev-frac/--split-date.")
    split_open = test[0].open_time
    warm_test = dev[-cfg.warmup_bars:] if cfg.warmup_bars else []
    parts = {"dev": (dev, []), "test": (test, warm_test)}

    results: dict = {}
    artifacts: dict[str, dict] = {}
    for period, (cs, warm) in parts.items():
        pr: dict = {}
        for variant in ("pattern", "sma_baseline"):
            run = await run_engine_period(s, cfg, cs, warm, variant)
            m = compute_metrics(s.equity_usd, run["trades"], run["curve"], run["exposure"])
            m["signals"] = run["signal_status"]
            m["kill_events"] = run["kill_events"]
            m["gaps_handled"] = run["gaps_handled"]
            m["effective_params"] = run["effective_params"]
            m["pending_order_cancelled_at_end"] = run["pending_cancelled_at_end"]
            pr[variant] = m
            artifacts[f"{variant}_{period}"] = run
        for name, cap in (("buy_and_hold", None), ("buy_and_hold_capped", s.max_notional_usd)):
            tr, curve, expo = buy_and_hold(cs, s.equity_usd, s.paper_slippage_bps, s.paper_fee_bps, cap)
            m = compute_metrics(s.equity_usd, tr, curve, [expo] * len(curve))
            pr[name] = m
            artifacts[f"{name}_{period}"] = {"trades": tr, "curve": curve, "signals": []}
        results[period] = pr

    cfg_dump = {"backtest": {k: v for k, v in asdict(cfg).items() if k != "tuned_windows"},
                "settings": _safe_config(s)}
    cfg_hash = _sha(_canon(cfg_dump).encode())[:16]
    sv = strategy_version()
    data_info = {
        "symbol": cfg.symbol, "interval": cfg.interval, "quality": quality.to_dict(),
        "range_utc": [_iso(candles[0].open_time), _iso(candles[-1].close_time)],
        "dev": {"candles": len(dev), "range_utc": [_iso(dev[0].open_time), _iso(dev[-1].close_time)],
                "fingerprint": fingerprint(dev)},
        "test": {"candles": len(test), "range_utc": [_iso(test[0].open_time), _iso(test[-1].close_time)],
                 "fingerprint": fingerprint(test), "warmup_bars_used": len(warm_test)},
        "split_open_time_utc": _iso(split_open),
        "split_rule": ("--split-date" if cfg.split_ms is not None else f"dev_frac={cfg.dev_frac} (urut waktu)"),
    }
    window_key = _canon([cfg.symbol, cfg.interval, test[0].open_time, test[-1].open_time, data_info["test"]["fingerprint"]])

    warnings: list[str] = []
    t_pat = results["test"]["pattern"]
    if t_pat["n_trades"] < 30:
        warnings.append(f"Strategi pola hanya {t_pat['n_trades']} trade di periode uji (<30): hasil tidak bisa "
                        f"dibedakan dari kebetulan; jangan ditafsirkan sebagai edge.")
    if quality.missing_candles:
        warnings.append(f"Ada {quality.missing_candles} candle hilang ({len(quality.gaps)} gap); lihat data.quality.gaps.")
    if quality.duplicates or quality.invalid or quality.out_of_order:
        warnings.append(f"Data dibersihkan: duplikat={quality.duplicates}, tidak valid={quality.invalid}, "
                        f"tidak berurutan={quality.out_of_order}.")
    for a, b, label in (cfg.tuned_windows or []):
        if test[0].open_time < b and test[-1].close_time > a:
            warnings.append(f"Periode uji beririsan dengan jendela yang sudah dipakai memilih konfigurasi "
                            f"({label}: {_iso(a)}..{_iso(b)}). Itu bukan uji out-of-sample yang bersih. "
                            f"Gunakan --end sebelum jendela itu, atau forward-test pada data baru.")
    st = t_pat["signals"]
    rej = sum(v for k, v in st.items() if k.startswith("rejected:"))
    if rej and st.get("rejected:price_deviation", 0) / (st.get("ordered", 0) + rej) > 0.2:
        warnings.append(
            f"{st['rejected:price_deviation']} dari {st.get('ordered', 0) + rej} sinyal yang sampai ke OrderManager "
            f"ditolak 'price_deviation'. Pada mode confirm, ref_price = OPEN candle konfirmasi sedangkan harga venue "
            f"~ CLOSE-nya, jadi candle konfirmasi dengan body > MAX_DEVIATION_BPS otomatis ditolak. Ini efek samping "
            f"jalur live saat ini (bukan filter yang dirancang) dan ikut berlaku di backtest ini.")
    prior = prior_configs_on_test(out_root, window_key, cfg_hash) if out_root else 0
    if prior:
        warnings.append(f"Jendela uji yang sama sudah dievaluasi dengan {prior} konfigurasi lain. Makin banyak "
                        f"konfigurasi yang dicoba pada data uji, makin besar peluang hasil bagus hanya kebetulan.")

    def row(name: str) -> dict:
        m = results["test"][name]
        return {k: m[k] for k in ("net_return_pct", "n_trades", "win_rate", "profit_factor",
                                  "max_drawdown_pct", "fees_total", "slippage_total", "avg_exposure_pct")}
    comparison = {n: row(n) for n in ("pattern", "buy_and_hold", "buy_and_hold_capped", "sma_baseline")}
    p_ret = comparison["pattern"]["net_return_pct"]
    comparison["pattern_beats_on_net_return"] = {n: bool(p_ret > comparison[n]["net_return_pct"])
                                                  for n in ("buy_and_hold", "buy_and_hold_capped", "sma_baseline")}
    ci = t_pat["expectancy_ci95"]
    comparison["pattern_expectancy_ci95_excludes_zero"] = None if ci is None else bool(ci[0] > 0 or ci[1] < 0)

    body = {"config": cfg_dump, "assumptions": ASSUMPTIONS, "data": data_info, "results": results,
            "comparison_test": comparison}
    created = dt.datetime.now(dt.timezone.utc)
    out = {
        "run_id": f"{created:%Y%m%dT%H%M%SZ}-{cfg_hash[:8]}",
        "created_at_utc": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reproducibility": {
            "config_hash": cfg_hash, "strategy_version": sv["version"], "strategy_files": sv["files"],
            "data_fingerprint": {"dev": data_info["dev"]["fingerprint"], "test": data_info["test"]["fingerprint"]},
            "result_digest": _sha(_canon(body).encode())[:16],
            "python": sys.version.split()[0], "platform": platform.platform(),
            "git_commit": _git_commit(), "argv": argv, "randomness": "tidak ada (bootstrap CI memakai seed tetap 12345)",
        },
        **body, "warnings": warnings, "definitions": DEFINITIONS,
    }
    if out_root is not None:
        d = out_root / out["run_id"]
        d.mkdir(parents=True, exist_ok=True)
        for key, art in artifacts.items():
            _write_trades(d / f"trades_{key}.csv", art["trades"])
            _write_curve(d / f"equity_{key}.csv", art["curve"])
            if art["signals"]:
                _write_signals(d / f"signals_{key}.csv", art["signals"])
        (d / "results.json").write_text(json.dumps(out, indent=2, default=str))
        _append_eval_log(out_root, {"ts": out["created_at_utc"], "window_key": window_key,
                                    "config_hash": cfg_hash, "strategy_version": sv["version"],
                                    "run_id": out["run_id"]})
        out["output_dir"] = str(d)
    return out
