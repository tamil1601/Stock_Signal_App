# execution (Planned)

Decoupled broker order-routing, position-sizing, and risk-management engine intended to replace manual order entry once strategies prove consistent out-of-sample and paper-trading expectancy.

## Planned Scope

* **Broker Adapter Interface:** Clean abstraction supporting Upstox Algo Trading API (requiring a dedicated Algo app + Static IP) or Zerodha Kite Connect without modifying `upstox-signals`.
* **Paper-Trading Simulator First:** Full dry-run execution ledger tracking simulated fills, slippage, and Zerodha/Upstox charges before enabling real capital.
* **Position Sizing Engine:** Automatic share quantity calculation from fixed per-trade risk (`%` of capital) and stop-loss distance.
* **Hard Risk Guardrails (Non-ML):**
  * Max daily loss limit and max concurrent open positions
  * Spread / thin-book filter before order placement
  * Macro & volatility kill-switch (blocks new longs during VIX or crude oil shocks)
  * Manual confirmation mode (`SEMI-AUTO`) before fully automated order placement

## Security Rules

* Order-placement credentials and tokens must never be committed to Git or shared with the read-only analytics token in `upstox-signals`.