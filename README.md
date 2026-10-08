# BTC Monitor

Binance (klines REST + trade WebSocket) → candle aggregator → pattern engine → order manager → execution venue (paper / Lighter).

```
REST klines ─┐                       ┌─ SQLite (candle, sinyal, order)
             ├─ Reconciler ──────────┤
WS trade ────┴─ CandleAggregator ────┴─ PatternEngine ─ OrderManager ─ Venue (Paper | Lighter)
                                                             │
                                          FastAPI + dashboard (127.0.0.1:8000)
```

## Jalankan (tanpa Docker, di VS Code)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # lalu isi API_TOKEN
pytest -q                   # semua tes harus hijau
python -m app.main          # buka http://127.0.0.1:8000
```

Di VS Code: **Run and Debug → "BTC Monitor (uvicorn)"**, atau Test Explorer untuk pytest.

## Jalankan dengan Docker (di server)

```bash
cp .env.example .env && nano .env
docker compose up -d --build
docker compose logs -f
```

Port dipetakan ke `127.0.0.1:8000` saja. Dari laptop, akses lewat SSH tunnel:

```bash
ssh -L 8000:127.0.0.1:8000 pute@100.77.240.71
# lalu buka http://127.0.0.1:8000
```

## Struktur

| Folder | Isi |
|---|---|
| `app/ingestion` | REST klines (paginasi, retry, rate-limit) dan WS trade (reconnect, reconnect terjadwal 23 jam) |
| `app/aggregation` | trade → OHLCV, dedupe id trade, hitung trade terlambat, flush saat market sepi |
| `app/storage` | SQLite (WAL). Antarmuka kecil, mudah diganti TimescaleDB |
| `app/patterns` | fitur (ATR, z-score volume), matcher (engulfing, pin bar, volume breakout, shape/korelasi), engine |
| `app/orders` | risk (sizing ATR fixed-fractional) dan OrderManager (semua gerbang pengaman) |
| `app/execution` | `PaperVenue` (jalan), `LighterVenue` (kerangka, belum ada logika order), router |
| `app/static` | dashboard (chart, status, sinyal, order, kill switch) |

## Cara kerja data

1. Startup: backfill `BACKFILL_CANDLES` candle closed per interval dari REST.
2. WS trade membangun candle live; saat candle close, dievaluasi pattern engine.
3. Tiap `RECONCILE_SEC` detik, 5 candle terakhir ditimpa data REST (sumber kebenaran).
4. Setiap WS reconnect, gap ditambal dari REST.
5. Evaluasi hanya jika 40 candle terakhir kontigu (tanpa gap).

## Pengaman Order Manager

Kill switch (manual / 3x order gagal beruntun / batas rugi harian) · feed trade basi · sinyal kedaluwarsa · cooldown · satu posisi sekaligus · deviasi harga vs venue · ukuran dibatasi `MAX_NOTIONAL_USD`.
Endpoint kontrol (`/api/kill`, `/api/resume`, `/api/close-position`) butuh header `x-api-token`.

## Yang BELUM selesai / perlu Anda ketahui

1. **`LighterVenue` sudah terhubung lewat `lighter-sdk`**, tapi tetap butuh validasi **testnet**
   sebelum `ALLOW_LIVE=true`. Presisi tiap pasar (BTC: `market_id=1`, `size_decimals=5`,
   `price_decimals=1`, `min_base=0.00007`) di-fetch live dari `orderBookDetails`; jangan hardcode.
   Entry + SL + TP dikirim sekali lewat **grouped order (OTO)** agar terikat; slippage gate lewat
   orderbook sebelum kirim. Jalankan dulu di testnet (`LIGHTER_TESTNET=true`) dan
   `LIGHTER_ACCOUNT_INDEX`/`LIGHTER_API_KEY_INDEX`/`LIGHTER_API_KEY` (40-byte key, bukan kunci Ethereum).
- **Backtester sudah ada** (`python -m app.backtest`). Jalankan sebelum nyalakan live
   untuk lihat edge riil vs biaya.
- Paper fill = harga candle ± slippage pada backtest; tidak mensimulasikan orderbook.
   Fee default 2 bps hanya asumsi; sesuaikan.
- Harga Binance dan Lighter tidak identik (basis, spread). Cek deviasi sudah ada dan
  `LighterVenue.get_price()` dipakai; pantau basis BTC-USD antar-venue.
- Jam server harus sinkron (NTP).
- REST default Binance pakai `data-api.binance.vision` (selalu publik; `api.binance.com` sering
  diblokir). Ganti via `BINANCE_REST_BASE` bila perlu.

## Konfigurasi Multi-Koin & Universe

Aplikasi memindai semua koin yang didefinisikan di **universe**. Universe dibaca dari:

1. `UNIVERSE_PATH=/path/ke/universe.json` — file JSON array objek
2. `UNIVERSE_JSON='[...]'` — env string JSON
3. Default — daftar 10 koin top (BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, LINK, MATIC)

Format file universe:
```json
[
  {"symbol": "BTCUSDT", "enabled": true, "intervals": ["5m","15m","1h","4h"],
   "min_daily_volume_usd": 1000000, "max_spread_bps": 15, "min_candles": 200},
  {"symbol": "ETHUSDT", "enabled": true, "intervals": ["5m","15m","1h","4h"]}
]
```

Setiap entry divalidasi: simbol format `*USDT`, interval yang didukung (5m/15m/1h/4h),
likuiditas minimum, spread maksimum, dan jumlah candle minimum. Satu koin yang gagal
diambil datanya tidak menghentikan pemindaian koin lain.

### Variable environment baru

| Variable | Default | Deskripsi |
|---|---|---|
| `UNIVERSE_PATH` | `""` | Path ke file universe JSON |
| `UNIVERSE_JSON` | `""` | Universe via env string JSON |
| `SCAN_INTERVAL_SEC` | `300` | Berapa sering scanner dijalankan (detik) |
| `DATA_FRESH_SEC` | `20` | Candle lebih lama dari ini dianggap stale |
| `HORIZON_BACKFILL` | `500,500,500,500` | Candle backfill per horizon (5m,15m,1h,4h) |
| `OPPORTUNITY_TTL_SEC` | `600` | TTL sinyal peluang (10 menit) |
| `MIN_RR` | `1.5` | Risk/reward minimum agar sinyal ditampilkan |

## Dashboard UI

Dashboard interaktif tersedia di `http://127.0.0.1:8000/`. Fitur:

- **Ringkasan pasar**: jumlah koin aktif, sinyal aktif, terakhir update, venue
- **Tabel peluang**: semua kolom yang diminta — koin, arah, horizon, entry zone,
  probabilitas estimasi, TP1-TP4, stop loss, RR, kedaluwarsa, status, data/likuiditas
- **Filter**: koin, arah (LONG/SHORT), horizon, status
- **Detail sinyal** (klik tombol "Detail"): chart harga, trend line, level entry/TP/SL,
  faktor pendukung/penentang, definisi probabilitas, status validasi
- **Data quality & likuiditas**: indikator visual per koin/horizon
- **Refresh manual**: tombol untuk memicu scan ulang

Dashboard hanya menampilkan data analisis — **tidak ada tombol beli/jual atau kontrol trading**.

### API Endpoints

| Method | Path | Deskripsi |
|---|---|---|
| `GET` | `/api/status` | Ringkasan pasar, venue, jumlah sinyal |
| `GET` | `/api/opportunities` | Daftar peluang (filter: symbol, side, horizon, status) |
| `GET` | `/api/opportunities/{signal_id}` | Detail satu peluang |
| `GET` | `/api/opportunities/data-quality` | Info data quality & likuiditas per (koin, horizon) |
| `POST` | `/api/opportunities/refresh` | Trigger scan manual |
| `GET` | `/api/candles?symbol=XXX&interval=Y&limit=Z` | Candle historis untuk chart |

### Probabilitas Estimasi

Probabilitas ditampilkan hanya jika sudah terkalibrasi pada data backtest yang valid (test/holdout).
Jika belum ada backtest untuk kombinasi (strategi, koin, horizon), tampilan menandai
**"belum tervalidasi"** dengan penjelasan. Untuk mengisi probabilitas:

```bash
python -m app.backtesting fetch --symbol BTCUSDT --interval 15m --days 540
python -m app.backtesting run --symbol BTCUSDT --interval 15m --equity 1000
```

Hasil backtest otomatis terbaca oleh `ProbCalibrator` dan probabilitas untuk kombinasi
yang bersangkutan akan tersedia di dashboard pada scan berikutnya.

### Prinsip Analisis (jangan dilewihi)

1. Sistem menggabungkan sumber data dan metode yang benar-benar diimplementasikan, bukan "semua kemungkinan".
2. Confidence bukan akurasi — hanya ditampilkan sebagai "probabilitas estimasi" jika terkalibrasi.
3. Hasil yang belum tervalidasi ditandai eksplisit, bukan dipaksakan sebagai angka.
4. Look-ahead bias, data leakage, survivorship bias, dan pemilihan parameter dihindari.
5. Data time series dipisahkan kronologis: pengembangan → validasi → uji. Jangan pernah diacak.
6. Backtest dilakukan setelah fee, spread, funding, dan slippage yang dapat dikonfigurasi.
7. Jangan optimalkan banyak parameter hingga backtest tampak bagus — bandingkan dengan baseline.
8. Hanya gunakan sumber data yang benar-benar tersedia — periksa kode, jangan mengasumsikan.

> **Catatan (ditambahkan bersama `app.backtesting`):** angka "fakta riil" di bawah berasal dari backtester lama
> (`app.backtest`) dan **bukan bukti edge**. Konfigurasi (confirm, filter, confidence 0.7, z 0.5) dipilih dengan
> melihat dua jendela yang sama (`scripts/sweep.py`), sampelnya hanya ~8-20 trade, cooldown dan batas rugi
> harian dimatikan, entry diisi di close candle, dan live `Engine` ternyata tidak memakai `MIN_VOLUME_ZSCORE` /
> `TREND_FILTER` / `VOLUME_GATE` dari konfigurasi (selalu default 0.0 / True / True). Pakai `app.backtesting`.

Jangan nyalakan `ALLOW_LIVE=true` sampai strategi lolah backtest riil di dua jendela (recent +
holdout). Backtester jalankan candle satu-persatu lewat store, jadi tidak ada look-ahead;
`--confirm` masuk berarti entry dinaikkan ke **candle berikutnya** hanya bila candle
berikutnya menutup di arah sinyal (hindari beli di puncak pola).

```bash
python -m app.backtest --interval 5m --days 14              # cek cepat (default gate: trend+volume+confirm)
python -m app.backtest --interval 15m --since 2026-09-08 --end 2026-09-22 --json   # holdout
python -m app.backtest --interval 15m --since 2026-09-22 --end 2026-10-06 --json   # recent (OOS)
```

**Fakta riil (BTC, paper fee 2 bps, slippage 1 bps):**
- 1m/5m pola default **tidak ada edge**: winrate 21–33%, RL-$80/-$96, DD ~$85. Trend/volume
  gate saja tidak cukup — itu overfit jika hanya lihat satu jendela (+29 holdout, -49 recent).
- 15m + `--confirm` (default ON sekarang) on trend+volume gate (z>=0.5), confidence 0.7:
  **holdout +16.47 (wr 59%, W2.6 vs L1.9, DD 8.3)** — recent -1.59 (near-flat, 8 fill, DD 8).
  Ini *edge kecil tapi nyata dan tahan-regime* (gabungan kedua jendela: +14.9, DD maks 8.3).

Ringkasnya: pola reversal candle di BTC butuh **timeframe ≥15m**, **confirmation next-bar**, dan
**gate volume/trend**. Jangan tuning angka hingga profit satu jendela — itu overfit, bukan edge.

`scripts/sweep.py` tersedia untuk sweep konfigurasi offline (fetch 2 jendela, larikan
variant di memori) bila mau bereksperimen lebih jauh.

## Lighter (ekskusi)

```
EXECUTION_MODE=lighter
ALLOW_LIVE=true
LIGHTER_URL=                # kosong = mainnet; isi bila mau URL lain
LIGHTER_TESTNET=true        # paket testnet
LIGHTER_ACCOUNT_INDEX=4
LIGHTER_API_KEY_INDEX=4
LIGHTER_API_KEY=<40-byte hex private key dari Lighter>
LIGHTER_SYMBOL=BTC          # sumber kebenaran untuk market discovery
LIGHTER_SLIPPAGE_BPS=20.0
LIGHTER_MONITOR_INTERVAL=10
```

### Konfigurasi live yang disarankan (setelah lolah backtest)

```
INTERVALS=15m               # 1m/5m default TIDAK ada edge; 15m baru punya (lihat tabel di atas)
MIN_CONFIDENCE=0.7          # pola kuat saja
VOLUME_GATE=true
MIN_VOLUME_ZSCORE=0.5       # candle konfirmasi butuh volume di atas rata-rata
TREND_FILTER=true
ENTRY_CONFIRM=true          # default engine; masuk di candle BERIKTINYA, bukan di puncak pola
```

`entry_confirm=True` (bawaan) memberi satu siklus candle latency pada live Engine: sinyal ditunda
satu candle, masuk hanya bila candle berikutnya menutup di arah sinyal — inti "jangan beli di puncak pola".
Nyalakan testnet dulu dengan konfigurasi di atas.

`LighterVenue.monitor()` (dijalankan Engine sekali startup bila mode lighter) memantau
posisi lewat REST dan memicu `on_position_closed` untuk daily-loss kill-switch. Jalankan
di testnet dulu; baru flip `LIGHTER_TESTNET=false` & `ALLOW_LIVE=true` untuk mainnet.


## Backtest realistis (`python -m app.backtesting`)

Menjalankan jalur keputusan yang **sama dengan live** (`Engine.handle_closed_candle` -> PatternEngine ->
konfirmasi -> OrderManager) di atas candle dari SQLite, dengan venue simulasi konservatif. Tidak ada order
nyata, kredensial, jaringan, atau `LighterVenue` (diuji). Tujuannya menguji apakah strategi mengalahkan
pembanding **setelah biaya**, bukan mengoptimalkannya.

```bash
# 1) isi SQLite (satu-satunya perintah yang memakai jaringan; REST publik, tanpa kredensial)
python -m app.backtesting fetch --symbol BTCUSDT --interval 15m --days 540

# 2) jalankan. --end sebelum jendela yang sudah dipakai sweep.py agar uji tetap bersih
python -m app.backtesting run --interval 15m --end 2026-09-08 --equity 1000
```

Hasil: `backtest_results/<run_id>/results.json` + CSV (`trades_*`, `equity_*`, `signals_*`) dan
`backtest_results/eval_log.jsonl`. Opsi penting: `--fee-bps`, `--slippage-bps`, `--fill-model`,
`--split-date` / `--dev-frac`, `--baseline-sma`, `--allow-gaps`, `--kill-resume`.

**Protokol.** Data dibagi KRONOLOGIS (tanpa shuffle): periode **dev** (awal) dan **test** (akhir). Parameter
hanya boleh diputuskan setelah melihat dev; test dilihat setelah konfigurasi dibekukan. Setiap evaluasi
dicatat di `eval_log.jsonl`; bila jendela uji yang sama dievaluasi dengan konfigurasi lain, laporan memberi
peringatan (makin banyak konfigurasi dicoba pada data uji, makin besar peluang "bagus" hanya kebetulan).
Jendela yang beririsan dengan `scripts/sweep.py` (2026-09-08..2026-10-06) ditandai tidak bersih.

**Pembanding (periode & biaya sama):** `pattern` (strategi aplikasi apa adanya), `buy_and_hold` (100% modal),
`buy_and_hold_capped` (modal = `MAX_NOTIONAL_USD`, agar sebanding eksposurnya), `sma_baseline` (momentum
SMA(50) cross lewat OrderManager yang sama; parameter tetap, jangan dituning).

**Asumsi eksekusi** (juga di `results.json -> assumptions`): entry terisi di OPEN candle berikutnya (+slippage);
semua exit bayar slippage + fee; SL dan TP dalam satu candle -> dianggap SL; gap melewati stop -> keluar di
open; stop/TP dihitung dari `ref_price` sinyal seperti live; gap data tidak diisi (posisi diratakan, sinyal
dilewati); kill switch `daily_loss_limit` dilepas di hari UTC berikutnya.

**Keterbatasan.** Funding perp, spread/kedalaman orderbook, partial fill, dan latensi tidak dimodelkan; SL/TP
dicek per candle (urutan intrabar tidak diketahui); drawdown dihitung dari ekuitas close tiap candle; harga
Binance != Lighter; sampel di bawah ~30 trade tidak bermakna secara statistik (laporan menyertakan CI95
bootstrap untuk expectancy). Definisi tiap metrik ada di `results.json -> definitions`.

**Perubahan kecil pada kode inti** (perilaku live tidak berubah): `models.now_ms()` bisa disimulasikan lewat
`simulated_clock`; `OrderManager._today()` memakai `now_ms()`; `Engine(venue=...)` opsional;
`SqliteStore.get_candles_range/candle_span`.
