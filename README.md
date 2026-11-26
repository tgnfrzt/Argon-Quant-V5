# 📈 Argon Quant V5 Trading Bot

![Status: Experimental](https://img.shields.io/badge/Status-Experimental%20%2F%20Research-f59e0b?style=flat)
![Mode: Paper Trading](https://img.shields.io/badge/Mode-Paper%20Sandbox%20Default-10b981?style=flat)
![Python: 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=flat)

> **⚠️ Experimental / Research Disclaimer:** This repository is an **experimental quantitative research & paper-trading sandbox**. Nothing in this codebase is financial advice. Do not risk real capital without exhaustive independent verification, risk controls, and understanding of execution/slippage behavior.

**Argon Quant V5** is an asyncio-driven multi-venue market scanner, institutional-style signal engine, wallet copy-trading tracker, and real-time Mission Control web dashboard designed around strict, honest fee and L2 orderbook slippage accounting.

---

## 🌟 Highlights

- **Real-Time Multi-Market Scanner (`core/market_scanner.py`)**: Evaluates momentum, relative volume, order-flow imbalance (OFI z-score), EMA ribbons, and VWAP reversion setups across crypto perpetuals and equities feeds (`core/data_ingestion.py`).
- **Institutional Quant & Honest-Fee Execution (`core/execution_router.py`, `core/risk_manager.py`)**: Models maker/taker fee hurdles, L2 orderbook walk slippage, ATR stop-loss/take-profit brackets, trailing stops, and daily drawdown breakers.
- **On-Chain & Whale Consensus Copy-Trading (`core/copy_trader.py`)**: Supports tracking Hyperliquid (`0x...`) and Solana wallets in paper simulation with consensus filtering and independent wallet sub-ledgers.
- **Optional Local AI Analyst (`core/ai_analyst.py`)**: Summarizes setups and market regime context.
- **Mission Control Web Dashboard (`web/server.py`, `web/static/index.html`)**: Live portfolio telemetry, open positions, honest fee breakdowns, backtesting view (`backtesting/historical_eval.py`), and balance reset controls.

---

## 🚀 Setup & Run

1. Install Python dependencies (asyncio exchange/HTTP libraries, PyYAML, pandas/numpy as needed):
   ```powershell
   pip install pyyaml aiohttp ccxt websockets
   ```
2. Optional sandbox API configuration:
   ```powershell
   copy config\keys.env.example config\keys.env
   ```
   Leave keys blank to run in **Live-Feed Paper Mode** using public market WebSockets + the internal orderbook fill engine.
3. Launch the engine & Mission Control UI (default non-8080 port configured in `config/settings.yaml`, e.g., `23847` or `--port 8420`):
   ```powershell
   python main.py --port 23847
   ```
   Open `http://127.0.0.1:23847` in your browser.
