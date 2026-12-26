import asyncio
import json
import os
import random
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from features import IST_OFFSET, SymbolState, compute_features, evaluate_signal

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "signals.db"
load_dotenv(BASE_DIR / ".env")

MOCK = os.getenv("MOCK", "1") == "1"
TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT = os.getenv("TELEGRAM_CHAT_ID", "").strip()

WATCHLIST_CFG = [
    {"symbol": "NIFTY50",  "nse_key": "NSE_INDEX|Nifty 50",   "bse_key": None,                  "group": "INDEX",  "mock_px": 25560.0, "prior": None},
    {"symbol": "PRISMOYO", "nse_key": "NSE_EQ|INE561T01021",  "bse_key": "BSE_EQ|INE561T01021", "group": "IPO",    "mock_px": 15.21,   "prior": (15.60, 14.51, 15.21)},
    {"symbol": "LALBABA",  "nse_key": "NSE_EQ|INE1EEP01028",  "bse_key": "BSE_EQ|INE1EEP01028", "group": "IPO",    "mock_px": 501.40,  "prior": None},
    {"symbol": "RELIANCE", "nse_key": "NSE_EQ|INE002A01018",  "bse_key": None,                  "group": "LIQUID", "mock_px": 1250.0,  "prior": None},
    {"symbol": "SBIN",     "nse_key": "NSE_EQ|INE062A01020",  "bse_key": None,                  "group": "LIQUID", "mock_px": 820.0,   "prior": None},
    {"symbol": "HDFCBANK", "nse_key": "NSE_EQ|INE040A01034",  "bse_key": None,                  "group": "LIQUID", "mock_px": 1750.0,  "prior": None},
]


def load_prior_hlc(symbol: str, fallback: tuple[float, float, float] | None):
    p = DATA_DIR / "daily" / f"{symbol}.parquet"
    if not p.exists():
        return fallback
    try:
        df = pd.read_parquet(p)
        if df.empty:
            return fallback
        df["d"] = pd.to_datetime(df["timestamp"]).dt.date
        last_d = df["d"].max()
        day = df[df["d"] == last_d]
        return (float(day["high"].max()), float(day["low"].min()), float(day["close"].iloc[-1]))
    except Exception:
        return fallback


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS signals (
            ts INTEGER, symbol TEXT, label TEXT, score INTEGER, ltp REAL, reasons TEXT
        )
        """
    )
    conn.commit()
    return conn


db = init_db()
states: dict[str, SymbolState] = {}
key_map: dict[str, tuple[str, str]] = {}
latest_feats: dict[str, dict] = {}
latest_sigs: dict[str, dict] = {}
recent_alerts: list[dict] = []
clients: set[WebSocket] = set()
event_queue: asyncio.Queue | None = None

for cfg in WATCHLIST_CFG:
    st = SymbolState(
        symbol=cfg["symbol"],
        nse_key=cfg["nse_key"],
        bse_key=cfg["bse_key"],
        group=cfg["group"],
        prior_hlc=load_prior_hlc(cfg["symbol"], cfg["prior"]),
    )
    states[cfg["symbol"]] = st
    key_map[cfg["nse_key"]] = (cfg["symbol"], "NSE")
    if cfg["bse_key"]:
        key_map[cfg["bse_key"]] = (cfg["symbol"], "BSE")


def send_telegram(sig: dict) -> None:
    if not (TG_TOKEN and TG_CHAT):
        return
    txt = (
        f"{sig['label']} | {sig['symbol']} @ ₹{sig['ltp']:.2f} "
        f"(score {sig['score']:+d})\n" + " · ".join(sig["reasons"])
    )
    try:
        requests.post(
            f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT, "text": txt},
            timeout=5,
        )
    except Exception:
        pass


def log_signal(sig: dict) -> None:
    db.execute(
        "INSERT INTO signals VALUES (?,?,?,?,?,?)",
        (sig["ts"], sig["symbol"], sig["label"], sig["score"], sig["ltp"], " | ".join(sig["reasons"])),
    )
    db.commit()
    recent_alerts.insert(0, sig)
    del recent_alerts[40:]
    threading.Thread(target=send_telegram, args=(sig,), daemon=True).start()


def seed_mock_history() -> None:
    now_min = (int(time.time()) // 60) * 60
    for cfg in WATCHLIST_CFG:
        st = states[cfg["symbol"]]
        px = cfg["mock_px"]
        st.cp = px
        if not st.prior_hlc:
            st.prior_hlc = (round(px * 1.022, 2), round(px * 0.982, 2), round(px, 2))
        vtt = 100_000.0
        cur = px * random.uniform(0.992, 1.006)
        for i in range(60, 0, -1):
            ts_ms = (now_min - i * 60) * 1000
            step = cur * random.gauss(0.0, 0.0022 if st.group == "IPO" else 0.001)
            cur = max(0.5, round(cur + step, 2))
            vol = random.randint(2500, 18000)
            vtt += vol
            sprd = 0.01 if cur < 250 else 0.05
            obi = max(-0.85, min(0.85, random.gauss(0.05, 0.3)))
            st.apply_nse_tick(
                ts_ms, cur, px, 0.0, vtt,
                round(cur - sprd / 2, 2), round(cur + sprd / 2, 2), obi, 50000, 48000,
            )
            if st.bse_key:
                st.apply_bse_tick(round(cur + random.choice([-0.02, -0.01, 0.0, 0.01, 0.02]), 2))
        nifty = states["NIFTY50"]
        if st.group != "INDEX":
            f = compute_features(st, nifty)
            latest_feats[st.symbol] = f
            sig, _ = evaluate_signal(st, f)
            latest_sigs[st.symbol] = sig


def process_and_build_packet(sym: str) -> dict | None:
    st = states[sym]
    if st.group == "INDEX":
        return {"type": "index", "symbol": sym, "ltp": round(st.ltp, 2), "day_pct": round(st.day_pct(), 2)}
    f = compute_features(st, states["NIFTY50"])
    sig, emit = evaluate_signal(st, f)
    latest_feats[sym] = f
    latest_sigs[sym] = sig
    if emit:
        log_signal(sig)
    return {
        "type": "tick",
        "symbol": sym,
        "features": f,
        "signal": sig,
        "emitted": emit,
        "bar": st.bars[-1] if st.bars else None,
    }


def enqueue_packet(loop: asyncio.AbstractEventLoop, pkt: dict) -> None:
    if event_queue is None:
        return
    def _put():
        if event_queue.full():
            try:
                event_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        event_queue.put_nowait(pkt)
    loop.call_soon_threadsafe(_put)


async def run_mock_feed(loop: asyncio.AbstractEventLoop) -> None:
    seed_mock_history()
    while True:
        now_ms = int(time.time() * 1000)
        for cfg in WATCHLIST_CFG:
            st = states[cfg["symbol"]]
            drift = random.gauss(0.0, 0.0018 if st.group == "IPO" else 0.0008)
            new_ltp = max(0.5, round(st.ltp * (1 + drift), 2))
            if st.group == "INDEX":
                st.apply_nse_tick(now_ms, new_ltp, st.cp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            else:
                sprd = 0.01 if new_ltp < 250 else round(random.choice([0.05, 0.10]), 2)
                obi = max(-0.9, min(0.9, st.obi * 0.65 + random.gauss(0.0, 0.28)))
                dvol = random.randint(200, 4500)
                if random.random() < 0.12:
                    dvol *= 5
                tbq = int(100000 * (1 + obi))
                tsq = int(100000 * (1 - obi))
                st.apply_nse_tick(
                    now_ms, new_ltp, st.cp, 0.0, st.vtt + dvol,
                    round(new_ltp - sprd / 2, 2), round(new_ltp + sprd / 2, 2),
                    obi, tbq, tsq,
                )
                if st.bse_key:
                    st.apply_bse_tick(round(new_ltp + random.gauss(0.0, 0.02 if new_ltp < 100 else 0.15), 2))
            pkt = process_and_build_packet(st.symbol)
            if pkt:
                enqueue_packet(loop, pkt)
        await asyncio.sleep(1.0)


def start_upstox_feed(loop: asyncio.AbstractEventLoop) -> None:
    if not TOKEN:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN missing in .env (set MOCK=1 to run offline)")
    import upstox_client

    keys = list(key_map.keys())
    cfg = upstox_client.Configuration()
    cfg.access_token = TOKEN
    streamer = upstox_client.MarketDataStreamerV3(upstox_client.ApiClient(cfg), keys, "full")
    streamer.auto_reconnect(True, 10, 5)

    def on_message(msg):
        feeds = msg.get("feeds", {})
        now_ms = int(time.time() * 1000)
        for k, payload in feeds.items():
            meta = key_map.get(k)
            if not meta:
                continue
            sym, exch = meta
            st = states[sym]
            ff = payload.get("fullFeed", {})
            if "indexFF" in ff:
                ltpc = ff["indexFF"].get("ltpc", {})
                st.apply_nse_tick(
                    now_ms, float(ltpc.get("ltp") or 0), float(ltpc.get("cp") or 0),
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )
            elif "marketFF" in ff:
                m = ff["marketFF"]
                ltpc = m.get("ltpc", {})
                ltp = float(ltpc.get("ltp") or 0)
                if exch == "BSE":
                    st.apply_bse_tick(ltp)
                else:
                    quotes = m.get("marketLevel", {}).get("bidAskQuote", [])
                    bs = sum(float(q.get("bidQ") or 0) for q in quotes)
                    as_ = sum(float(q.get("askQ") or 0) for q in quotes)
                    obi = (bs - as_) / (bs + as_) if (bs + as_) > 0 else 0.0
                    bb = float(quotes[0].get("bidP") or 0) if quotes else 0.0
                    ba = float(quotes[0].get("askP") or 0) if quotes else 0.0
                    st.apply_nse_tick(
                        int(ltpc.get("ltt") or now_ms), ltp, float(ltpc.get("cp") or 0),
                        float(m.get("atp") or 0), float(m.get("vtt") or 0),
                        bb, ba, obi, float(m.get("tbq") or 0), float(m.get("tsq") or 0),
                    )
            pkt = process_and_build_packet(sym)
            if pkt:
                enqueue_packet(loop, pkt)

    streamer.on("message", on_message)
    streamer.on("error", lambda e: print("UPSTOX ERR:", e))
    streamer.connect()


async def broadcaster() -> None:
    assert event_queue is not None
    while True:
        pkt = await event_queue.get()
        if not clients:
            continue
        raw = json.dumps(pkt)
        dead = []
        for ws in list(clients):
            try:
                await ws.send_text(raw)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global event_queue
    loop = asyncio.get_running_loop()
    event_queue = asyncio.Queue(maxsize=500)
    bcast_task = asyncio.create_task(broadcaster())
    mock_task = None
    if MOCK:
        mock_task = asyncio.create_task(run_mock_feed(loop))
    else:
        threading.Thread(target=start_upstox_feed, args=(loop,), daemon=True).start()
    yield
    bcast_task.cancel()
    if mock_task:
        mock_task.cancel()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/snapshot")
def snapshot():
    symbols = {}
    for sym, st in states.items():
        if st.group == "INDEX":
            continue
        symbols[sym] = {
            "features": latest_feats.get(sym) or compute_features(st, states["NIFTY50"]),
            "signal": latest_sigs.get(sym) or {"symbol": sym, "label": "NEUTRAL", "score": 0, "reasons": [], "ltp": st.ltp},
            "bars": list(st.bars),
        }
    n = states["NIFTY50"]
    return {
        "mode": "MOCK" if MOCK else "LIVE",
        "nifty": {"ltp": round(n.ltp, 2), "day_pct": round(n.day_pct(), 2)},
        "symbols": symbols,
        "alerts": recent_alerts,
    }


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        clients.discard(ws)