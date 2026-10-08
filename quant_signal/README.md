# quant_signal: sinyal LONG/SHORT dengan gerbang probabilitas 75%

Hanya analisis. Tidak ada eksekusi order otomatis. Sinyal keluar hanya jika probabilitas
TERKALIBRASI >= 75% dan expected value setelah biaya > 0.

## Struktur (urutan pembuatan)
| Langkah | File | Isi |
|---|---|---|
| 1 | `labeling.py` | Triple-barrier: TP kena sebelum SL dalam N candle? (long & short) |
| 2 | `features.py`, `data.py` | Fitur tanpa look-ahead, klines Binance, cek gap data |
| 3-4 | `walkforward.py` | Logreg + LightGBM, walk-forward expanding, purging label |
| 5 | `walkforward.py`, `report.py` | Kalibrasi probabilitas + reliability table (interval Wilson) |
| 6-7 | `gate.py` | TP/SL dari ATR, gerbang p>=0.75 & EV>0 |
| 8 | `gate.py` | Format sinyal: arah, entry, TP, SL, probabilitas |
| uji | `tests/` | 9 tes (label, no-lookahead, gerbang, walk-forward) |

## Menjalankan
```bash
pip install -r requirements.txt
python -m pytest tests -q
python run_backtest.py --synthetic --edge 0        # random walk: harus 0 sinyal
python run_backtest.py --synthetic --edge 1.5      # ada edge buatan: harus ditemukan
python run_backtest.py --symbol BTCUSDT --interval 15m --days 365 --cache btc_15m.csv \
    --fee-bps 5 --slip-bps 2 --k-tp 1.0 --k-sl 1.5 --horizon 16
```

## Yang WAJIB kamu sesuaikan
- `--fee-bps` dan `--slip-bps`: isi dengan biaya NYATA di venue eksekusimu (Lighter), per sisi.
  Biaya inilah penentu terbesar apakah sebuah sinyal untung.
- `--k-tp/--k-sl/--horizon`: ini mendefinisikan arti "75%". Kalau diubah, latih ulang dan uji ulang.
- Baca VONIS di akhir laporan. Hanya "LAYAK LANJUT KE PAPER TRADING" yang berarti boleh lanjut,
  dan itu pun bukan bukti final.

## Batasan yang perlu kamu ingat
- Label mengasumsikan entry di OPEN candle berikutnya; di live, entry = harga terkini saat candle close.
  Selisihnya ditutup oleh slippage, jadi ukur slippage nyata saat paper trading.
- Timeout dihitung kalah dengan rugi sebesar SL di perhitungan EV (konservatif).
- Hasil di data sintetis hanya membuktikan pipeline bekerja, BUKAN bahwa pasar nyata punya edge.

## Berikutnya (langkah 9-10)
Mesin sinyal live (WebSocket -> fitur -> model tersimpan -> gerbang), paper trading, dan monitoring
hit rate rolling per bucket yang otomatis mematikan sinyal jika bucket 75%+ turun di bawah klaimnya.
