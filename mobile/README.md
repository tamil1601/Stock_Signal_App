# mobile (Planned)

Mobile client for monitoring live NSE signals, intraday charts, swing probabilities, and real-time trade alerts away from the desktop.

## Planned Scope

* **Live Signal Feed:** Real-time watchlist and alert stream connected to `upstox-signals` over REST (`GET /api/snapshot`) and WebSocket (`WS /ws`).
* **Interactive Charts:** Candlesticks with VWAP, `S1`/`P`/`R1` levels, and OBI indicator.
* **Push Alerts:** Instant notifications for high-conviction `LONG WATCH`, `SHORT/EXIT WATCH`, and `KILL-SWITCH` events.
* **Order Review Flow:** Quick position-sizing preview and one-tap handoff to `execution/` once live order routing is enabled.

## Planned Architecture Notes

* **Backend Contract:** Consumes the existing JSON schema served by `upstox-signals/app.py` without duplicating indicator or ML logic on the client.
* **Network & Security (Pre-Release Requirements):** Before connecting over anything other than local Wi-Fi, add token authentication, TLS/HTTPS (`wss://`), and restricted CORS to the FastAPI backend.