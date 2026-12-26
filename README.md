# Stock Signal App

A modular NSE equity analytics, machine-learning signal engine, and live trading dashboard built on the Upstox V3 API. Designed as a monorepo that starts with real-time signal generation and manual execution, and expands into a mobile client and a decoupled order-execution layer.

## Repository Structure

| Module | Status | Description |
| :--- | :--- | :--- |
| [`upstox-signals/`](./upstox-signals/README.md) | Active | FastAPI backend, Upstox V3 WebSocket feed, historical backfill, LightGBM swing/intraday pipelines, and web dashboard |
| [`mobile/`](./mobile/README.md) | Planned | Mobile frontend for live charts, real-time signal monitoring, and push notifications |
| [`execution/`](./execution/README.md) | Planned | Decoupled broker order-routing, position sizing, and automated risk/kill-switch engine |

## Architecture Overview

```text
Upstox V3 Market Feed + Yahoo Finance Macro
                 │
                 ▼
   ┌───────────────────────────┐
   │      upstox-signals/      │
   │  • Parquet Data Store     │
   │  • Feature & Rule Engine  │
   │  • LightGBM ML Models     │
   │  • FastAPI + WebSocket    │
   └──────┬───────────┬────────┘
          │           │
          ▼           ▼
     mobile/      execution/
  (Live UI &      (Order Routing &
   Alerts)         Risk Controls)
```

## Core Design Principles

* **Read-only data separated from order execution:** Market streaming runs on a long-lived read-only Upstox Analytics token; live order placement will live strictly inside `execution/` with broker-level IP and risk guardrails.
* **Cost-aware ML labeling:** Triple-barrier labels account for Indian brokerage, STT, exchange fees, stamp duty, GST, DP charges, and slippage.
* **Leak-free validation:** Strict chronological walk-forward validation with purge gaps and prior-session macro alignment.
* **Offline-first testing:** Full `MOCK=1` simulator mode allows end-to-end UI and pipeline testing outside market hours.

## Roadmap

- [x] Upstox V3 instrument resolver and incremental 10y daily / 5y 1m intraday / 10y macro backfill
- [x] Real-time feature engine (VWAP, 5-depth OBI, RVOL, Nifty RS, pivots) and FastAPI + Lightweight Charts dashboard
- [x] 10-year walk-forward LightGBM swing pipeline (`train_swing.py`)
- [ ] 5-year intraday LightGBM pipeline (`train_intraday.py`) with 1m-verified exits
- [ ] Live model inference and Macro Kill-Switch integration in `app.py`
- [ ] Mobile frontend (`mobile/`)
- [ ] Paper & live broker execution service (`execution/`)

## Disclaimer

This repository is a personal software engineering and quantitative analytics project for educational and research purposes only. Nothing in this project constitutes financial or investment advice.