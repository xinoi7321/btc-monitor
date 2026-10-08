"""Backtester realistis untuk BTC Monitor.

Menjalankan jalur keputusan yang SAMA dengan live (`Engine.handle_closed_candle` ->
PatternEngine -> OrderManager) di atas candle historis dari SQLite, dengan venue simulasi
yang konservatif (fill di open candle berikutnya, fee + slippage, SL diprioritaskan atas TP).
Tidak pernah memakai LighterVenue, kredensial, atau jaringan saat menjalankan backtest.
"""
