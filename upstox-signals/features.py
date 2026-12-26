from collections import deque
from dataclasses import dataclass, field
import time

IST_OFFSET = 19800


@dataclass
class SymbolState:
    symbol: str
    nse_key: str
    group: str
    bse_key: str | None = None
    ltp: float = 0.0
    bse_ltp: float = 0.0
    cp: float = 0.0
    atp: float = 0.0
    vtt: float = 0.0
    prev_vtt: float | None = None
    best_bid: float = 0.0
    best_ask: float = 0.0
    spread: float = 0.0
    obi: float = 0.0
    tbq: float = 0.0
    tsq: float = 0.0
    cum_pv: float = 0.0
    cum_vol: float = 0.0
    session_high: float = 0.0
    session_low: float = 0.0
    prior_hlc: tuple[float, float, float] | None = None
    bars: deque = field(default_factory=lambda: deque(maxlen=400))
    last_signal_label: str = "NEUTRAL"
    last_alert_ts: float = 0.0

    def apply_nse_tick(self, ts_ms: int, ltp: float, cp: float, atp: float, vtt: float,
                       best_bid: float, best_ask: float, obi: float, tbq: float, tsq: float) -> None:
        if ltp <= 0:
            return
        self.ltp = ltp
        if cp > 0:
            self.cp = cp
        if atp > 0:
            self.atp = atp
        self.best_bid = best_bid
        self.best_ask = best_ask
        self.spread = round(best_ask - best_bid, 4) if (best_bid > 0 and best_ask > 0) else 0.0
        self.obi = round(obi, 4)
        self.tbq = tbq
        self.tsq = tsq

        dvol = 0.0
        if vtt > 0:
            if self.prev_vtt is not None and vtt >= self.prev_vtt:
                dvol = vtt - self.prev_vtt
            self.prev_vtt = vtt
            self.vtt = vtt

        if self.session_high == 0 or ltp > self.session_high:
            self.session_high = ltp
        if self.session_low == 0 or ltp < self.session_low:
            self.session_low = ltp

        if dvol > 0:
            self.cum_pv += ltp * dvol
            self.cum_vol += dvol

        bar_t = (ts_ms // 1000 // 60) * 60 + IST_OFFSET
        vwap_val = self.vwap()
        if self.bars and self.bars[-1]["time"] == bar_t:
            b = self.bars[-1]
            b["high"] = max(b["high"], ltp)
            b["low"] = min(b["low"], ltp)
            b["close"] = ltp
            b["volume"] += dvol
            b["vwap"] = round(vwap_val, 2)
        else:
            self.bars.append({
                "time": bar_t,
                "open": ltp,
                "high": ltp,
                "low": ltp,
                "close": ltp,
                "volume": dvol,
                "vwap": round(vwap_val, 2),
            })

    def apply_bse_tick(self, ltp: float) -> None:
        if ltp > 0:
            self.bse_ltp = ltp

    def vwap(self) -> float:
        if self.atp > 0:
            return self.atp
        if self.cum_vol > 0:
            return self.cum_pv / self.cum_vol
        return self.ltp

    def pivots(self) -> dict:
        if self.prior_hlc:
            h, l, c = self.prior_hlc
        elif self.session_high > 0 and self.session_low > 0 and self.cp > 0:
            h, l, c = self.session_high, self.session_low, self.cp
        else:
            return {"p": 0.0, "s1": 0.0, "r1": 0.0}
        p = (h + l + c) / 3
        return {
            "p": round(p, 2),
            "s1": round(2 * p - h, 2),
            "r1": round(2 * p - l, 2),
        }

    def day_pct(self) -> float:
        return ((self.ltp / self.cp) - 1) * 100 if self.cp > 0 else 0.0


def _ret(bars: list[dict], lookback: int) -> float:
    if len(bars) <= lookback or bars[-1 - lookback]["close"] <= 0:
        return 0.0
    return round(((bars[-1]["close"] / bars[-1 - lookback]["close"]) - 1) * 100, 2)


def compute_features(st: SymbolState, nifty: SymbolState | None) -> dict:
    bars = list(st.bars)
    vwap = st.vwap()
    dist_vwap = ((st.ltp / vwap) - 1) * 100 if vwap > 0 else 0.0
    spread_pct = (st.spread / st.ltp) * 100 if st.ltp > 0 else 0.0

    rvol = 1.0
    if len(bars) >= 4:
        prev_vols = [b["volume"] for b in bars[-21:-1] if b["volume"] > 0]
        avg_v = sum(prev_vols) / len(prev_vols) if prev_vols else 0.0
        if avg_v > 0:
            rvol = round(bars[-1]["volume"] / avg_v, 2)

    wick_top = 0.0
    if bars:
        b = bars[-1]
        rng = b["high"] - b["low"]
        if rng > 0:
            wick_top = round((b["high"] - max(b["open"], b["close"])) / rng, 2)

    nifty_pct = nifty.day_pct() if nifty else 0.0
    rs_nifty = round(st.day_pct() - nifty_pct, 2)
    nse_bse_gap = round(st.ltp - st.bse_ltp, 2) if (st.bse_key and st.bse_ltp > 0) else None
    piv = st.pivots()

    return {
        "symbol": st.symbol,
        "group": st.group,
        "ltp": round(st.ltp, 2),
        "bse_ltp": round(st.bse_ltp, 2) if st.bse_ltp > 0 else None,
        "cp": round(st.cp, 2),
        "day_pct": round(st.day_pct(), 2),
        "vwap": round(vwap, 2),
        "dist_vwap_pct": round(dist_vwap, 2),
        "ret_1m": _ret(bars, 1),
        "ret_5m": _ret(bars, 5),
        "ret_15m": _ret(bars, 15),
        "rvol": rvol,
        "best_bid": round(st.best_bid, 2),
        "best_ask": round(st.best_ask, 2),
        "spread": round(st.spread, 2),
        "spread_pct": round(spread_pct, 3),
        "obi": st.obi,
        "tbq": int(st.tbq),
        "tsq": int(st.tsq),
        "wick_top": wick_top,
        "rs_nifty": rs_nifty,
        "nifty_pct": round(nifty_pct, 2),
        "nse_bse_gap": nse_bse_gap,
        "pivots": piv,
    }


def predict_prob(feats: dict) -> float | None:
    return None


def evaluate_signal(st: SymbolState, feats: dict, cooldown_sec: int = 180) -> tuple[dict, bool]:
    score = 0
    reasons: list[str] = []

    if feats["spread_pct"] > 0.35:
        return {
            "symbol": st.symbol,
            "label": "THIN BOOK",
            "score": 0,
            "prob": None,
            "reasons": [f"Wide spread {feats['spread_pct']:.2f}%"],
            "ltp": feats["ltp"],
            "ts": int(time.time()),
        }, False

    if feats["dist_vwap_pct"] >= 0.15:
        score += 1
        reasons.append(f"+{feats['dist_vwap_pct']:.2f}% vs VWAP")
    elif feats["dist_vwap_pct"] <= -0.15:
        score -= 1
        reasons.append(f"{feats['dist_vwap_pct']:.2f}% vs VWAP")

    obi_thr = 0.25 if st.group == "IPO" else 0.20
    if feats["obi"] >= obi_thr:
        score += 1
        reasons.append(f"OBI {feats['obi']:+.2f}")
    elif feats["obi"] <= -obi_thr:
        score -= 1
        reasons.append(f"OBI {feats['obi']:+.2f}")

    if feats["rvol"] >= 1.5:
        if feats["ret_1m"] > 0:
            score += 1
            reasons.append(f"RVOL {feats['rvol']}x up")
        elif feats["ret_1m"] < 0:
            score -= 1
            reasons.append(f"RVOL {feats['rvol']}x down")

    if feats["rs_nifty"] >= 0.6:
        score += 1
        reasons.append(f"RS {feats['rs_nifty']:+.2f}% vs Nifty")
    elif feats["rs_nifty"] <= -0.6:
        score -= 1
        reasons.append(f"RS {feats['rs_nifty']:+.2f}% vs Nifty")

    s1, r1 = feats["pivots"]["s1"], feats["pivots"]["r1"]
    if st.group == "IPO" and feats["wick_top"] >= 0.6 and feats["rvol"] >= 1.5:
        score -= 1
        reasons.append("Upper-wick rejection")
    if r1 > 0 and feats["ltp"] >= r1:
        reasons.append(f"At/above R1 ₹{r1}")
    elif s1 > 0 and feats["ltp"] <= s1:
        reasons.append(f"At/below S1 ₹{s1}")

    prob = predict_prob(feats)
    if score >= 3:
        label = "LONG WATCH"
    elif score <= -3:
        label = "SHORT/EXIT WATCH"
    else:
        label = "NEUTRAL"

    sig = {
        "symbol": st.symbol,
        "label": label,
        "score": score,
        "prob": prob,
        "reasons": reasons or ["Range-bound / no trigger"],
        "ltp": feats["ltp"],
        "ts": int(time.time()),
    }

    now = time.time()
    emit = (
        label != "NEUTRAL"
        and (label != st.last_signal_label or (now - st.last_alert_ts) >= cooldown_sec)
    )
    if emit:
        st.last_signal_label = label
        st.last_alert_ts = now
    elif label == "NEUTRAL":
        st.last_signal_label = "NEUTRAL"
    return sig, emit