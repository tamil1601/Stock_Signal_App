import gzip
import json
from pathlib import Path
import requests

FEEDS = {
    "NSE": "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz",
    "BSE": "https://assets.upstox.com/market-quote/instruments/exchange/BSE.json.gz",
}
CACHE_DIR = Path(__file__).resolve().parent / "data" / "instruments"


def load_exchange(exchange: str) -> list[dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{exchange}.json"
    if not path.exists():
        r = requests.get(FEEDS[exchange], timeout=30)
        r.raise_for_status()
        data = gzip.decompress(r.content)
        path.write_bytes(data)
    return json.loads(path.read_text(encoding="utf-8"))


def find_equity_key(symbol: str, exchange: str = "NSE") -> str:
    segment = f"{exchange}_EQ"
    sym = symbol.upper()
    for row in load_exchange(exchange):
        if row.get("segment") == segment and row.get("trading_symbol", "").upper() == sym:
            return row["instrument_key"]
    raise KeyError(f"{symbol} not found on {exchange}")


if __name__ == "__main__":
    for sym in ["RELIANCE", "SBIN", "HDFCBANK", "PRISMOYO", "LALBABA"]:
        try:
            print(sym, "->", find_equity_key(sym, "NSE"))
        except KeyError as e:
            print(e)