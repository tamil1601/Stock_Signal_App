import argparse
import os
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

from instruments import find_equity_key

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DAILY_DIR = DATA_DIR / "daily"
INTRA_DIR = DATA_DIR / "intraday_5m"
MACRO_DIR = DATA_DIR / "macro"

load_dotenv(BASE_DIR / ".env")

INDEX_KEYS = {
    "NIFTY50": "NSE_INDEX|Nifty 50",
    "BANKNIFTY": "NSE_INDEX|Nifty Bank",
    "INDIAVIX": "NSE_INDEX|India VIX",
}

LIQUID_SYMBOLS = [
    "SBIN", "HDFCBANK", "ICICIBANK", "AXISBANK", "KOTAKBANK",
    "TATASTEEL", "HINDALCO", "RELIANCE", "ONGC",
    "INFY", "HCLTECH", "BEL", "NTPC", "ITC", "CIPLA",
]

IPO_SYMBOLS = ["PRISMOYO", "LALBABA"]

MACRO_TICKERS = {
    "brent": "BZ=F",
    "gold": "GC=F",
    "usdinr": "INR=X",
    "dxy": "DX-Y.NYB",
    "sp500": "^GSPC",
    "nasdaq100": "^NDX",
    "us10y": "^TNX",
}

INTRA_FLOOR = date(2022, 1, 1)


def make_session() -> requests.Session:
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN missing in .env")
    s = requests.Session()
    s.headers.update({"Accept": "application/json", "Authorization": f"Bearer {token}"})
    return s


def request_candles(session: requests.Session, key: str, unit: str, interval: int,
                    start: date, end: date) -> list:
    encoded = quote(key, safe="")
    url = (
        f"https://api.upstox.com/v3/historical-candle/"
        f"{encoded}/{unit}/{interval}/{end.isoformat()}/{start.isoformat()}"
    )
    for attempt in range(5):
        r = session.get(url, timeout=25)
        if r.status_code == 200:
            return r.json().get("data", {}).get("candles", [])
        if r.status_code in (429, 500, 502, 503, 504):
            wait = min(30.0, 1.5 * (2 ** attempt))
            time.sleep(wait)
            continue
        r.raise_for_status()
    raise RuntimeError(f"Failed after retries: {url}")


def fetch_upstox_range(session: requests.Session, key: str, unit: str, interval: int,
                       start: date, end: date, chunk_days: int, pause: float) -> pd.DataFrame:
    rows = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=chunk_days), end)
        rows.extend(request_candles(session, key, unit, interval, cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
        time.sleep(pause)

    if not rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "oi"])

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume", "oi"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def save_incremental(out_path: Path, session: requests.Session, key: str, unit: str,
                     interval: int, default_start: date, end: date, chunk_days: int,
                     pause: float, force: bool) -> int:
    existing = pd.DataFrame()
    start = default_start
    if out_path.exists() and not force:
        existing = pd.read_parquet(out_path)
        if not existing.empty:
            last_dt = pd.to_datetime(existing["timestamp"]).max().date()
            start = max(default_start, last_dt)

    fresh = fetch_upstox_range(session, key, unit, interval, start, end, chunk_days, pause)
    if existing.empty:
        merged = fresh
    elif fresh.empty:
        merged = existing
    else:
        merged = (
            pd.concat([existing, fresh], ignore_index=True)
            .drop_duplicates("timestamp")
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_path, index=False)
    return len(merged)


def resolve_universe(include_ipos: bool) -> dict[str, tuple[str, bool]]:
    universe = {k: (v, False) for k, v in INDEX_KEYS.items()}
    for sym in LIQUID_SYMBOLS:
        universe[sym] = (find_equity_key(sym, "NSE"), False)
    if include_ipos:
        for sym in IPO_SYMBOLS:
            try:
                universe[sym] = (find_equity_key(sym, "NSE"), True)
            except KeyError:
                print(f"[skip] {sym} not found in NSE master")
    return universe


def backfill_daily(session: requests.Session, years: int, force: bool) -> None:
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    end = date.today()
    start_full = end - timedelta(days=365 * years + 3)
    start_ipo = end - timedelta(days=60)
    universe = resolve_universe(include_ipos=True)

    for label, (key, is_ipo) in universe.items():
        start = start_ipo if is_ipo else start_full
        n = save_incremental(
            DAILY_DIR / f"{label}.parquet",
            session, key, "days", 1, start, end, chunk_days=1800, pause=0.15, force=force,
        )
        print(f"[daily] {label:10s} -> {n:6,d} rows")


def backfill_intraday(session: requests.Session, interval: int, force: bool) -> None:
    out_dir = DATA_DIR / f"intraday_{interval}m"
    out_dir.mkdir(parents=True, exist_ok=True)
    end = date.today()
    start_ipo = end - timedelta(days=30)
    universe = resolve_universe(include_ipos=True)

    for label, (key, is_ipo) in universe.items():
        start = start_ipo if is_ipo else INTRA_FLOOR
        n = save_incremental(
            out_dir / f"{label}.parquet",
            session, key, "minutes", interval, start, end, chunk_days=28, pause=0.15, force=force,
        )
        print(f"[{interval}m]    {label:10s} -> {n:7,d} rows")


def backfill_macro(years: int) -> None:
    MACRO_DIR.mkdir(parents=True, exist_ok=True)
    end = date.today() + timedelta(days=1)
    start = date.today() - timedelta(days=365 * years + 15)
    frames = []

    for name, ticker in MACRO_TICKERS.items():
        df = yf.download(
            ticker,
            start=start.isoformat(),
            end=end.isoformat(),
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        if df.empty:
            print(f"[macro] {name:10s} ({ticker}) -> EMPTY")
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        s = df["Close"].rename(name)
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        frames.append(s)
        print(f"[macro] {name:10s} ({ticker:8s}) -> {len(s):5,d} rows")

    macro = pd.concat(frames, axis=1).sort_index()
    macro.index.name = "date"
    out = MACRO_DIR / "macro_daily.parquet"
    macro.reset_index().to_parquet(out, index=False)
    print(f"[macro] saved -> {out} ({len(macro):,d} dates)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["macro", "daily", "intraday", "all"], default="all")
    p.add_argument("--years", type=int, default=10)
    p.add_argument("--interval", type=int, default=1)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if args.only in ("macro", "all"):
        backfill_macro(args.years)

    if args.only in ("daily", "intraday", "all"):
        session = make_session()
        if args.only in ("daily", "all"):
            backfill_daily(session, args.years, args.force)
        if args.only in ("intraday", "all"):
            backfill_intraday(session, args.interval, args.force)


if __name__ == "__main__":
    main()