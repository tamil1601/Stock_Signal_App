import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DAILY_DIR = DATA_DIR / "daily"
INTRA_1M_DIR = DATA_DIR / "intraday_1m"
MACRO_PATH = DATA_DIR / "macro" / "macro_daily.parquet"
MODEL_DIR = BASE_DIR / "models"

SECTOR_MAP = {
    "SBIN": 0, "HDFCBANK": 0, "ICICIBANK": 0, "AXISBANK": 0, "KOTAKBANK": 0,
    "TATASTEEL": 1, "HINDALCO": 1, "RELIANCE": 1, "ONGC": 1,
    "INFY": 2, "HCLTECH": 2,
    "BEL": 3, "NTPC": 3,
    "ITC": 4, "CIPLA": 4,
}
SYMBOLS = list(SECTOR_MAP.keys())

FEATURE_COLS = [
    "sector_id",
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d",
    "gap_pct", "body_pct", "range_pct", "upper_wick", "lower_wick",
    "dist_ema20", "dist_ema50", "dist_ema200", "ema20_50_spread",
    "rsi_14", "atr_pct_14", "vol_ratio_20", "pos_20d",
    "nifty_ret_1d", "nifty_ret_5d", "nifty_ret_20d", "nifty_dist_ema50",
    "rs_nifty_1d", "rs_nifty_5d", "rs_nifty_20d",
    "banknifty_ret_5d", "rs_banknifty_5d",
    "vix_close", "vix_ret_5d", "vix_ratio_20",
    "brent_ret_1d", "brent_ret_5d",
    "gold_ret_1d", "gold_ret_5d",
    "usdinr_ret_1d", "usdinr_ret_5d",
    "dxy_ret_1d", "dxy_ret_5d",
    "sp500_ret_1d", "sp500_ret_5d",
    "nasdaq100_ret_1d", "nasdaq100_ret_5d",
    "us10y_chg_1d", "us10y_chg_5d",
]


def to_ist_date(s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(s)
    if dt.dt.tz is not None:
        dt = dt.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return dt.dt.normalize()


def zerodha_delivery_cost_pct(capital: float, slippage_bps: float) -> float:
    stt = 0.0020
    exch = 0.0000297 * 2
    sebi = 0.000001 * 2
    stamp = 0.00015
    gst = 0.18 * (exch + sebi)
    dp = 15.34 / max(capital, 1000.0)
    slip = slippage_bps / 10000.0
    return stt + exch + sebi + stamp + gst + dp + slip


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def load_daily(name: str) -> pd.DataFrame:
    path = DAILY_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run: python backfill.py --only daily")
    df = pd.read_parquet(path)
    df["date"] = to_ist_date(df["timestamp"])
    df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return df[["date", "open", "high", "low", "close", "volume"]]


def load_macro_features() -> pd.DataFrame:
    if not MACRO_PATH.exists():
        raise FileNotFoundError(f"Missing {MACRO_PATH}. Run: python backfill.py --only macro")
    m = pd.read_parquet(MACRO_PATH)
    m["date"] = pd.to_datetime(m["date"]).dt.tz_localize(None).dt.normalize()
    m = m.drop_duplicates("date").sort_values("date").set_index("date").ffill()

    out = pd.DataFrame(index=m.index)
    for col in ["brent", "gold", "usdinr", "dxy", "sp500", "nasdaq100"]:
        if col in m.columns:
            out[f"{col}_ret_1d"] = m[col].pct_change(1).clip(-0.15, 0.15)
            out[f"{col}_ret_5d"] = m[col].pct_change(5).clip(-0.25, 0.25)
        else:
            out[f"{col}_ret_1d"] = np.nan
            out[f"{col}_ret_5d"] = np.nan

    if "us10y" in m.columns:
        out["us10y_chg_1d"] = m["us10y"].diff(1).clip(-0.5, 0.5)
        out["us10y_chg_5d"] = m["us10y"].diff(5).clip(-1.0, 1.0)
    else:
        out["us10y_chg_1d"] = np.nan
        out["us10y_chg_5d"] = np.nan

    return out.reset_index()


def load_index_features() -> pd.DataFrame:
    nifty = load_daily("NIFTY50")
    bank = load_daily("BANKNIFTY")
    vix = load_daily("INDIAVIX")

    n = pd.DataFrame({"date": nifty["date"]})
    n["nifty_ret_1d"] = nifty["close"].pct_change(1).clip(-0.12, 0.12)
    n["nifty_ret_5d"] = nifty["close"].pct_change(5).clip(-0.20, 0.20)
    n["nifty_ret_20d"] = nifty["close"].pct_change(20).clip(-0.35, 0.35)
    n_ema50 = nifty["close"].ewm(span=50, adjust=False).mean()
    n["nifty_dist_ema50"] = (nifty["close"] / n_ema50 - 1.0).clip(-0.25, 0.25)

    b = pd.DataFrame({
        "date": bank["date"],
        "banknifty_ret_5d": bank["close"].pct_change(5).clip(-0.25, 0.25),
    })

    v = pd.DataFrame({"date": vix["date"]})
    v["vix_close"] = vix["close"].clip(5.0, 80.0)
    v["vix_ret_5d"] = vix["close"].pct_change(5).clip(-0.6, 1.5)
    v["vix_ratio_20"] = (vix["close"] / vix["close"].rolling(20).mean() - 1.0).clip(-0.5, 1.5)

    return n.merge(b, on="date", how="left").merge(v, on="date", how="left")


def load_1m_lookup(symbol: str) -> dict:
    p = INTRA_1M_DIR / f"{symbol}.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p, columns=["timestamp", "high", "low"])
    if df.empty:
        return {}
    df["date"] = to_ist_date(df["timestamp"])
    return {
        d: (g["high"].to_numpy(), g["low"].to_numpy())
        for d, g in df.groupby("date", sort=False)
    }


def resolve_tie_1m(lookup: dict, dt: pd.Timestamp, tp_px: float, sl_px: float) -> str:
    bars = lookup.get(dt)
    if not bars:
        return "SL"
    highs, lows = bars
    for h, l in zip(highs, lows):
        hit_sl = l <= sl_px
        hit_tp = h >= tp_px
        if hit_sl:
            return "SL"
        if hit_tp:
            return "TP"
    return "SL"


def label_triple_barrier(df: pd.DataFrame, symbol: str, tp_pct: float, sl_pct: float,
                         horizon: int, cost_pct: float) -> pd.DataFrame:
    n = len(df)
    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    dates = df["date"].to_numpy()

    lookup_1m = load_1m_lookup(symbol)
    y = np.full(n, np.nan)
    net_ret = np.full(n, np.nan)
    hold_days = np.full(n, np.nan)
    exit_dates = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    outcomes = np.full(n, "", dtype=object)

    for i in range(n - horizon):
        entry = opens[i + 1]
        if not np.isfinite(entry) or entry <= 0:
            continue
        tp_px = entry * (1.0 + tp_pct)
        sl_px = entry * (1.0 - sl_pct)
        exit_px = closes[i + horizon]
        exit_idx = i + horizon
        outcome = "TIME"

        for step in range(1, horizon + 1):
            k = i + step
            if step > 1:
                if opens[k] <= sl_px:
                    exit_px, exit_idx, outcome = opens[k], k, "SL"
                    break
                if opens[k] >= tp_px:
                    exit_px, exit_idx, outcome = opens[k], k, "TP"
                    break

            hit_sl = lows[k] <= sl_px
            hit_tp = highs[k] >= tp_px
            if hit_sl and hit_tp:
                first = resolve_tie_1m(lookup_1m, pd.Timestamp(dates[k]), tp_px, sl_px)
                if first == "TP":
                    exit_px, exit_idx, outcome = tp_px, k, "TP"
                else:
                    exit_px, exit_idx, outcome = sl_px, k, "SL"
                break
            elif hit_sl:
                exit_px, exit_idx, outcome = sl_px, k, "SL"
                break
            elif hit_tp:
                exit_px, exit_idx, outcome = tp_px, k, "TP"
                break

        gross = (exit_px / entry) - 1.0
        net = gross - cost_pct
        y[i] = 1.0 if (outcome == "TP" and net > 0) else 0.0
        net_ret[i] = net
        hold_days[i] = exit_idx - i
        exit_dates[i] = dates[exit_idx]
        outcomes[i] = outcome

    df["y"] = y
    df["net_ret"] = net_ret
    df["hold_days"] = hold_days
    df["exit_date"] = exit_dates
    df["outcome"] = outcomes
    return df


def build_symbol_frame(symbol: str, idx_df: pd.DataFrame, macro_df: pd.DataFrame,
                       tp_pct: float, sl_pct: float, horizon: int, cost_pct: float,
                       include_labels: bool = True) -> pd.DataFrame:
    df = load_daily(symbol)
    c, o, h, l, v = df["close"], df["open"], df["high"], df["low"], df["volume"]
    prev_c = c.shift(1)

    df["symbol"] = symbol
    df["sector_id"] = SECTOR_MAP[symbol]
    df["ret_1d"] = c.pct_change(1).clip(-0.15, 0.15)
    df["ret_3d"] = c.pct_change(3).clip(-0.25, 0.25)
    df["ret_5d"] = c.pct_change(5).clip(-0.30, 0.30)
    df["ret_10d"] = c.pct_change(10).clip(-0.40, 0.40)
    df["ret_20d"] = c.pct_change(20).clip(-0.50, 0.50)

    df["gap_pct"] = (o / prev_c - 1.0).clip(-0.12, 0.12)
    df["body_pct"] = ((c - o) / o.replace(0, np.nan)).clip(-0.15, 0.15)
    rng = (h - l).replace(0, np.nan)
    df["range_pct"] = (rng / c).clip(0.0, 0.20)
    df["upper_wick"] = ((h - np.maximum(o, c)) / rng).fillna(0.0).clip(0.0, 1.0)
    df["lower_wick"] = ((np.minimum(o, c) - l) / rng).fillna(0.0).clip(0.0, 1.0)

    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema200 = c.ewm(span=200, adjust=False).mean()
    df["dist_ema20"] = (c / ema20 - 1.0).clip(-0.30, 0.30)
    df["dist_ema50"] = (c / ema50 - 1.0).clip(-0.40, 0.40)
    df["dist_ema200"] = (c / ema200 - 1.0).clip(-0.50, 0.75)
    df["ema20_50_spread"] = (ema20 / ema50 - 1.0).clip(-0.25, 0.25)

    df["rsi_14"] = compute_rsi(c, 14)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["atr_pct_14"] = (tr.rolling(14).mean() / c).clip(0.0, 0.15)
    df["vol_ratio_20"] = (v / v.rolling(20).mean().replace(0, np.nan)).clip(0.0, 10.0)

    lo20 = l.rolling(20).min()
    hi20 = h.rolling(20).max()
    df["pos_20d"] = ((c - lo20) / (hi20 - lo20).replace(0, np.nan)).clip(0.0, 1.0)

    df = df.merge(idx_df, on="date", how="left")
    df["rs_nifty_1d"] = df["ret_1d"] - df["nifty_ret_1d"]
    df["rs_nifty_5d"] = df["ret_5d"] - df["nifty_ret_5d"]
    df["rs_nifty_20d"] = df["ret_20d"] - df["nifty_ret_20d"]
    df["rs_banknifty_5d"] = df["ret_5d"] - df["banknifty_ret_5d"]

    df = pd.merge_asof(
        df.sort_values("date"),
        macro_df.sort_values("date"),
        on="date",
        direction="backward",
        allow_exact_matches=False,
    )

    if include_labels:
        df = label_triple_barrier(df, symbol, tp_pct, sl_pct, horizon, cost_pct)
    return df


def build_dataset(tp_pct: float, sl_pct: float, horizon: int, cost_pct: float,
                  include_labels: bool = True) -> pd.DataFrame:
    idx_df = load_index_features()
    macro_df = load_macro_features()
    frames = [
        build_symbol_frame(sym, idx_df, macro_df, tp_pct, sl_pct, horizon, cost_pct, include_labels)
        for sym in SYMBOLS
    ]
    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values(["date", "symbol"]).reset_index(drop=True)
    return full


def decay_weights(dates: pd.Series, half_life_years: float) -> np.ndarray:
    age_days = (dates.max() - dates).dt.days.to_numpy(dtype=float)
    return np.power(0.5, age_days / (365.25 * half_life_years))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def fit_fold(train_df: pd.DataFrame, horizon: int, half_life: float):
    unique_dates = np.sort(train_df["date"].unique())
    split_idx = int(len(unique_dates) * 0.82)
    fit_cutoff = unique_dates[max(0, split_idx - horizon)]
    cal_start = unique_dates[split_idx]

    fit_part = train_df[train_df["date"] <= fit_cutoff]
    cal_part = train_df[train_df["date"] >= cal_start]

    w_fit = decay_weights(fit_part["date"], half_life)
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1200,
        learning_rate=0.025,
        num_leaves=31,
        max_depth=5,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        fit_part[FEATURE_COLS],
        fit_part["y"].astype(int),
        sample_weight=w_fit,
        categorical_feature=["sector_id"],
        eval_set=[(cal_part[FEATURE_COLS], cal_part["y"].astype(int))],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )

    raw_cal = model.predict_proba(cal_part[FEATURE_COLS])[:, 1]
    calibrator = LogisticRegression(C=10.0)
    calibrator.fit(logit(raw_cal).reshape(-1, 1), cal_part["y"].astype(int))
    return model, calibrator


def apply_calibrator(raw_p: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    z = coef * logit(raw_p) + intercept
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def non_overlapping_trades(df: pd.DataFrame, prob_col: str, threshold: float) -> pd.DataFrame:
    chosen = []
    for _, grp in df.sort_values("date").groupby("symbol", sort=False):
        next_free = pd.Timestamp.min
        for row in grp.itertuples(index=False):
            if getattr(row, prob_col) >= threshold and row.date > next_free:
                chosen.append(row)
                next_free = pd.Timestamp(row.exit_date) if pd.notna(row.exit_date) else row.date
    return pd.DataFrame(chosen) if chosen else pd.DataFrame(columns=df.columns)


def summarize_trades(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"n": 0, "win_rate": 0.0, "avg_net": 0.0, "pf": 0.0, "sum_net": 0.0}
    r = trades["net_ret"].to_numpy()
    wins = r[r > 0].sum()
    losses = -r[r < 0].sum()
    pf = float(wins / losses) if losses > 0 else float("inf")
    return {
        "n": int(len(r)),
        "win_rate": float((r > 0).mean() * 100),
        "avg_net": float(r.mean() * 100),
        "pf": pf,
        "sum_net": float(r.sum() * 100),
    }


def score_latest(tp_pct: float, sl_pct: float, horizon: int, cost_pct: float) -> None:
    meta_path = MODEL_DIR / "swing_meta.json"
    model_path = MODEL_DIR / "swing_lgb.txt"
    if not (meta_path.exists() and model_path.exists()):
        raise FileNotFoundError("Train the model first: python train_swing.py")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(model_path))
    full = build_dataset(tp_pct, sl_pct, horizon, cost_pct, include_labels=False)
    latest = full.sort_values("date").groupby("symbol", as_index=False).tail(1)

    raw_p = booster.predict(latest[meta["features"]])
    prob = apply_calibrator(raw_p, meta["cal_coef"], meta["cal_intercept"])
    latest = latest.assign(prob=prob).sort_values("prob", ascending=False)

    thr = meta["threshold"]
    print(f"\nSwing Bias as of {latest['date'].max().date()} (threshold P >= {thr:.2f})")
    print(f"{'SYMBOL':10s} {'CLOSE':>9s} {'P(TP)':>7s} {'RSI14':>6s} {'VIX':>6s} {'BRENT1D':>8s} {'BIAS':>12s}")
    print("-" * 66)
    for r in latest.itertuples(index=False):
        kill = (
            (pd.notna(r.vix_ret_5d) and r.vix_ret_5d > 0.25)
            or (pd.notna(r.brent_ret_1d) and abs(r.brent_ret_1d) > 0.05)
            or (pd.notna(r.nifty_ret_1d) and r.nifty_ret_1d < -0.025)
        )
        if kill:
            bias = "KILL-SWITCH"
        elif r.prob >= thr:
            bias = "BULLISH"
        elif r.prob <= meta["bear_threshold"]:
            bias = "BEARISH"
        else:
            bias = "NEUTRAL"
        b1 = f"{r.brent_ret_1d * 100:+.2f}%" if pd.notna(r.brent_ret_1d) else "   n/a"
        print(f"{r.symbol:10s} {r.close:9.2f} {r.prob:7.3f} {r.rsi_14:6.1f} {r.vix_close:6.2f} {b1:>8s} {bias:>12s}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tp", type=float, default=0.035)
    p.add_argument("--sl", type=float, default=0.020)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--capital", type=float, default=20000.0)
    p.add_argument("--slippage-bps", type=float, default=5.0)
    p.add_argument("--half-life", type=float, default=3.5)
    p.add_argument("--start-test-year", type=int, default=2022)
    p.add_argument("--score-latest", action="store_true")
    args = p.parse_args()

    cost_pct = zerodha_delivery_cost_pct(args.capital, args.slippage_bps)
    if args.score_latest:
        score_latest(args.tp, args.sl, args.horizon, cost_pct)
        return

    print(
        f"Building 10y swing dataset | TP=+{args.tp*100:.1f}% SL=-{args.sl*100:.1f}% "
        f"H={args.horizon}d | Est. Zerodha CNC cost={cost_pct*100:.3f}%"
    )
    full = build_dataset(args.tp, args.sl, args.horizon, cost_pct, include_labels=True)
    labeled = full.dropna(subset=["y", "net_ret", "dist_ema200"]).copy()
    labeled["year"] = labeled["date"].dt.year
    print(f"Labeled rows: {len(labeled):,d} | Date range: {labeled['date'].min().date()} -> {labeled['date'].max().date()}")
    print(f"Base TP hit rate: {labeled['y'].mean()*100:.2f}% | Unfiltered avg net ret: {labeled['net_ret'].mean()*100:+.3f}%\n")

    test_years = sorted(y for y in labeled["year"].unique() if y >= args.start_test_year)
    oof_parts = []
    gain_accum = np.zeros(len(FEATURE_COLS))

    print(f"{'YEAR':6s} {'ROWS':>6s} {'AUC':>6s} {'BRIER':>7s} {'TRADES':>7s} {'WIN%':>7s} {'AVG_NET%':>9s} {'PF':>6s}")
    print("-" * 62)

    for yr in test_years:
        test_df = labeled[labeled["year"] == yr].copy()
        test_start = test_df["date"].min()
        purge_cutoff = test_start - pd.Timedelta(days=args.horizon * 2 + 2)
        train_df = labeled[labeled["date"] <= purge_cutoff]
        if len(train_df) < 5000 or len(test_df) < 100:
            continue

        model, cal = fit_fold(train_df, args.horizon, args.half_life)
        raw_p = model.predict_proba(test_df[FEATURE_COLS])[:, 1]
        coef = float(cal.coef_[0][0])
        intercept = float(cal.intercept_[0])
        test_df["prob"] = apply_calibrator(raw_p, coef, intercept)
        oof_parts.append(test_df)
        gain_accum += model.booster_.feature_importance(importance_type="gain")

        auc = roc_auc_score(test_df["y"], test_df["prob"])
        brier = brier_score_loss(test_df["y"], test_df["prob"])
        trades = non_overlapping_trades(test_df, "prob", threshold=0.45)
        st = summarize_trades(trades)
        print(
            f"{yr:<6d} {len(test_df):6d} {auc:6.3f} {brier:7.4f} "
            f"{st['n']:7d} {st['win_rate']:6.1f}% {st['avg_net']:+8.3f}% {st['pf']:6.2f}"
        )

    oof = pd.concat(oof_parts, ignore_index=True)
    print("\nThreshold sweep on combined OOS non-overlapping trades:")
    print(f"{'THRESH':>7s} {'TRADES':>7s} {'WIN%':>7s} {'AVG_NET%':>9s} {'SUM_NET%':>9s} {'PF':>6s}")
    best_thr, best_score = 0.45, -1e9
    for thr in [0.38, 0.42, 0.45, 0.48, 0.50, 0.53, 0.56]:
        tr = non_overlapping_trades(oof, "prob", thr)
        st = summarize_trades(tr)
        print(
            f"{thr:7.2f} {st['n']:7d} {st['win_rate']:6.1f}% "
            f"{st['avg_net']:+8.3f}% {st['sum_net']:+8.1f}% {st['pf']:6.2f}"
        )
        score = st["avg_net"] * np.sqrt(st["n"]) if st["n"] >= 40 else -1e9
        if score > best_score:
            best_score, best_thr = score, thr

    print(f"\nPer-stock OOS breakdown at P >= {best_thr:.2f}:")
    best_trades = non_overlapping_trades(oof, "prob", best_thr)
    rows = []
    for sym in SYMBOLS:
        st = summarize_trades(best_trades[best_trades["symbol"] == sym])
        rows.append((sym, st["n"], st["win_rate"], st["avg_net"], st["pf"]))
    rows.sort(key=lambda x: x[3], reverse=True)
    for sym, n_t, wr, avg_n, pf in rows:
        print(f"  {sym:10s} trades={n_t:3d}  win={wr:5.1f}%  avg_net={avg_n:+6.3f}%  PF={pf:5.2f}")

    imp = sorted(zip(FEATURE_COLS, gain_accum), key=lambda x: x[1], reverse=True)[:12]
    print("\nTop 12 features by gain:")
    for feat, g in imp:
        print(f"  {feat:20s} {g:10.1f}")

    final_model, final_cal = fit_fold(labeled, args.horizon, args.half_life)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    final_model.booster_.save_model(str(MODEL_DIR / "swing_lgb.txt"))
    oof.to_parquet(MODEL_DIR / "swing_oof_predictions.parquet", index=False)

    meta = {
        "features": FEATURE_COLS,
        "sector_map": SECTOR_MAP,
        "tp_pct": args.tp,
        "sl_pct": args.sl,
        "horizon": args.horizon,
        "cost_pct": cost_pct,
        "threshold": best_thr,
        "bear_threshold": round(float(oof["prob"].quantile(0.20)), 3),
        "cal_coef": float(final_cal.coef_[0][0]),
        "cal_intercept": float(final_cal.intercept_[0]),
        "trained_through": str(labeled["date"].max().date()),
        "oos_auc": float(roc_auc_score(oof["y"], oof["prob"])),
        "oos_brier": float(brier_score_loss(oof["y"], oof["prob"])),
    }
    (MODEL_DIR / "swing_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved model -> {MODEL_DIR / 'swing_lgb.txt'}")
    print(f"Saved meta  -> {MODEL_DIR / 'swing_meta.json'}")


if __name__ == "__main__":
    main()