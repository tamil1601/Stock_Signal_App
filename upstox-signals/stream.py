import os
import sqlite3
import time
import upstox_client
from dotenv import load_dotenv
from instruments import find_equity_key

load_dotenv()
TOKEN = os.environ["UPSTOX_ACCESS_TOKEN"]

db = sqlite3.connect("data/ticks.db", check_same_thread=False)
db.execute(
    """
    CREATE TABLE IF NOT EXISTS ticks (
        ts_ms INTEGER,
        key TEXT,
        ltp REAL,
        ltq REAL,
        cp REAL,
        atp REAL,
        vtt REAL,
        best_bid REAL,
        best_ask REAL,
        spread REAL,
        obi_d5 REAL,
        tbq REAL,
        tsq REAL
    )
    """
)
db.commit()


def extract_tick(key: str, payload: dict):
    ff = payload.get("fullFeed", {})
    now_ms = int(time.time() * 1000)

    if "indexFF" in ff:
        ltpc = ff["indexFF"].get("ltpc", {})
        return (now_ms, key, float(ltpc.get("ltp") or 0), 0.0, float(ltpc.get("cp") or 0),
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    m = ff.get("marketFF")
    if not m:
        return None

    ltpc = m.get("ltpc", {})
    quotes = m.get("marketLevel", {}).get("bidAskQuote", [])
    bid_sum = sum(float(q.get("bidQ") or 0) for q in quotes)
    ask_sum = sum(float(q.get("askQ") or 0) for q in quotes)
    obi = (bid_sum - ask_sum) / (bid_sum + ask_sum) if (bid_sum + ask_sum) > 0 else 0.0
    best_bid = float(quotes[0].get("bidP") or 0) if quotes else 0.0
    best_ask = float(quotes[0].get("askP") or 0) if quotes else 0.0
    spread = round(best_ask - best_bid, 4) if (best_bid and best_ask) else 0.0

    return (
        int(ltpc.get("ltt") or now_ms),
        key,
        float(ltpc.get("ltp") or 0),
        float(ltpc.get("ltq") or 0),
        float(ltpc.get("cp") or 0),
        float(m.get("atp") or 0),
        float(m.get("vtt") or 0),
        best_bid,
        best_ask,
        spread,
        round(obi, 4),
        float(m.get("tbq") or 0),
        float(m.get("tsq") or 0),
    )


def main():
    keys = [
        "NSE_INDEX|Nifty 50",
        "NSE_INDEX|Nifty Bank",
        find_equity_key("RELIANCE"),
        find_equity_key("SBIN"),
        find_equity_key("PRISMOYO", "NSE"),
        find_equity_key("PRISMOYO", "BSE"),
    ]

    cfg = upstox_client.Configuration()
    cfg.access_token = TOKEN
    streamer = upstox_client.MarketDataStreamerV3(upstox_client.ApiClient(cfg), keys, "full")
    streamer.auto_reconnect(True, 10, 5)

    def on_message(msg):
        feeds = msg.get("feeds", {})
        rows = [r for k, v in feeds.items() if (r := extract_tick(k, v))]
        if rows:
            db.executemany("INSERT INTO ticks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            db.commit()
            for r in rows:
                print(f"{r[1]:26s} LTP={r[2]:8.2f} sprd={r[9]:.2f} OBI={r[10]:+.3f} ATP={r[5]:.2f}")

    streamer.on("message", on_message)
    streamer.on("error", lambda e: print("ERR:", e))
    streamer.on("close", lambda *a: print("CLOSED:", a))
    streamer.connect()


if __name__ == "__main__":
    main()