# upstox-signals

Core market-data ingestion, feature engineering, machine-learning training, and real-time FastAPI signal dashboard for NSE equities.

## Features

* **Dual Watchlist Modes:**
  * **Liquid NSE (15 Nifty 50 stocks):** Pooled universe across Banks, Metals/Energy, IT, Power/Cap Goods, and FMCG/Pharma paired with `NIFTY50`, `BANKNIFTY`, and `INDIAVIX`.
  * **IPO Monitor:** Rule-based microstructure tracker (VWAP distance, 5-depth OBI, RVOL, upper-wick rejection, and NSE–BSE price gap) for newly listed equities without multi-year history.
* **Historical Data Pipeline (`backfill.py`):** Incremental Parquet downloads for 10-year daily bars, 5-year 1-minute intraday bars (Upstox V3), and 10-year daily global macro indicators (Brent Crude, Gold, USD/INR, DXY, S&P 500, Nasdaq 100, US 10Y via `yfinance`).
* **Swing ML Pipeline (`train_swing.py`):** LightGBM triple-barrier classifier with exponential recency weighting, Platt probability calibration, expanding yearly walk-forward validation, and Zerodha CNC delivery cost modeling.
* **Live Dashboard (`app.py` + `static/index.html`):** FastAPI + WebSocket server streaming live candlesticks, VWAP, `S1`/`P`/`R1` pivots, OBI gauge, SQLite alert logging, optional Telegram notifications, and an inline Zerodha charge/breakeven calculator.

## Project Layout

```text
upstox-signals/
├── app.py             # FastAPI server, WebSocket broadcaster, mock/live feed runner
├── backfill.py        # Incremental Upstox V3 & macro Parquet downloader
├── features.py        # Live bar aggregator, microstructure features & rule scorer
├── instruments.py     # Upstox NSE/BSE instrument master resolver
├── stream.py          # Standalone Upstox V3 WebSocket listener
├── train_swing.py     # 10-year daily + macro LightGBM walk-forward trainer
├── static/
│   └── index.html     # TradingView Lightweight Charts frontend
├── .env.example       # Environment variable template
└── requirements.txt   # Python dependencies
```

## Setup

```powershell
cd upstox-signals
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
```

Edit `.env`:
* Set `MOCK=1` to test the dashboard offline with synthetic ticks (no token required).
* Set `MOCK=0` and paste your read-only Upstox Analytics token into `UPSTOX_ACCESS_TOKEN` for live market streaming and backfilling.

## Usage

### 1. Run the Dashboard
```powershell
.\.venv\Scripts\uvicorn app:app --port 8000
```
Open `http://127.0.0.1:8000`.

### 2. Pull Historical Data
```powershell
# 10-year daily global macro (no Upstox token required)
.\.venv\Scripts\python.exe backfill.py --only macro

# 10-year daily NSE equity/index candles + 5-year 1-minute intraday candles
.\.venv\Scripts\python.exe backfill.py --only daily
.\.venv\Scripts\python.exe backfill.py --only intraday
```

### 3. Train & Score the Swing Model
```powershell
# Run 10-year expanding walk-forward validation and save model to models/
.\.venv\Scripts\python.exe train_swing.py

# Score the latest trading session across all 15 stocks
.\.venv\Scripts\python.exe train_swing.py --score-latest
```

## API Endpoints

* `GET /` — Serves the web dashboard
* `GET /api/snapshot` — Returns current mode (`MOCK`/`LIVE`), Nifty 50 state, active symbol bars/features/signals, and recent alerts
* `WS /ws` — Real-time tick, bar, and signal alert stream