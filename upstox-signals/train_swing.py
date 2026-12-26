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

CS_RANK_BASE = ["ret_5d", "ret_20d", "rsi_14", "vol_ratio_20"]

# Strictly stock-specific & cross-sectional features (no shared macro/VIX levels)
FEATURE_COLS = [
    "sector_id",
    "ret_1d_norm", "ret_5d_norm", "ret_20d_norm",
    "dist_ema20_norm", "dist_ema50_norm", "dist_ema200_norm",
    "rsi_14", "pos_20d", "vol_ratio_20",
    "rs_nifty_5d", "rs_nifty_20d",
    "cs_rank_ret_5d", "cs_rank_ret_20d", "cs_rank_rsi_14", "cs_rank_vol_ratio_20",
]


def to_ist_date(s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(s)
    if dt.dt.tz is not None:
        dt = dt.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return dt.dt.normalize().astype("datetime64[ns]")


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


def load_regime_table() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    nifty = load_daily("NIFTY50")
    vix = load_daily("INDIAVIX")

    reg = pd.DataFrame({"date": nifty["date"]})
    reg["nifty_ret_1d"] = nifty["close"].pct_change(1).clip(-0.12, 0.12)
    reg["nifty_ret_5d"] = nifty["close"].pct_change(5).clip(-0.20, 0.20)
    reg["nifty_ret_20d"] = nifty["close"].pct_change(20).clip(-0.35, 0.35)
    n_ema50 = nifty["close"].ewm(span=50, adjust=False).mean()
    reg["nifty_above_ema50"] = nifty["close"] > n_ema50

    v = pd.DataFrame({"date": vix["date"]})
    v["vix_close"] = vix["close"].clip(5.0, 80.0)
    v["vix_ret_5d"] = vix["close"].pct_change(5).clip(-0.6, 1.5)
    reg = reg.merge(v, on="date", how="left")

    if MACRO_PATH.exists():
        m = pd.read_parquet(MACRO_PATH)
        m["date"] = pd.to_datetime(m["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
        m = m.drop_duplicates("date").sort_values("date").set_index("date").ffill()
        brent = pd.DataFrame({
            "date": m.index,
            "brent_ret_1d": m["brent"].pct_change(1).clip(-0.15, 0.15) if "brent" in m.columns else np.nan,
        }).reset_index(drop=True)
        reg = pd.merge_asof(
            reg.sort_values("date"),
            brent.sort_values("date"),
            on="date",
            direction="backward",
            allow_exact_matches=False,
        )
    else:
        reg["brent_ret_1d"] = np.nan

    reg["kill_switch"] = (
        (reg["vix_ret_5d"].fillna(0.0) > 0.25)
        | (reg["brent_ret_1d"].fillna(0.0).abs() > 0.05)
        | (reg["nifty_ret_1d"].fillna(0.0) < -0.025)
    )
    reg["regime_ok"] = (
        reg["nifty_above_ema50"].fillna(False)
        & (reg["vix_close"].fillna(25.0) < 22.0)
        & (~reg["kill_switch"])
    )

    nifty_open_map = nifty.set_index("date")["open"]
    nifty_close_map = nifty.set_index("date")["close"]
    return reg, nifty_open_map, nifty_close_map


def label_swing(df: pd.DataFrame, nifty_open_map: pd.Series, nifty_close_map: pd.Series,
                horizon: int, sl_atr: float, min_sl: float, max_sl: float,
                cost_pct: float) -> pd.DataFrame:
    n = len(df)
    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    atrs = df["atr_pct_14"].to_numpy()
    dates = df["date"].to_numpy()

    n_open_dict = nifty_open_map.to_dict()
    n_close_dict = nifty_close_map.to_dict()

    y = np.full(n, np.nan)
    excess_ret = np.full(n, np.nan)
    net_ret = np.full(n, np.nan)
    hold_days = np.full(n, np.nan)
    exit_dates = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    outcomes = np.full(n, "", dtype=object)

    for i in range(n - horizon):
        entry = opens[i + 1]
        atr_i = atrs[i]
        if not np.isfinite(entry) or entry <= 0 or not np.isfinite(atr_i) or atr_i <= 0:
            continue

        # 1) Pure H-day excess return vs Nifty 50 (training target)
        d_entry = pd.Timestamp(dates[i + 1])
        d_h = pd.Timestamp(dates[i + horizon])
        n_ent = n_open_dict.get(d_entry, np.nan)
        n_ext = n_close_dict.get(d_h, np.nan)
        if np.isfinite(n_ent) and np.isfinite(n_ext) and n_ent > 0:
            stock_h_ret = (closes[i + horizon] / entry) - 1.0
            nifty_h_ret = (n_ext / n_ent) - 1.0
            ex = stock_h_ret - nifty_h_ret
            excess_ret[i] = ex
            y[i] = 1.0 if ex > 0.0 else 0.0

        # 2) Realistic swing trade simulation: wide EOD stop -> next open exit, else H-day close
        sl_pct = float(np.clip(sl_atr * atr_i, min_sl, max_sl))
        sl_px = entry * (1.0 - sl_pct)
        exit_px = closes[i + horizon]
        exit_idx = i + horizon
        outcome = "TIME"

        for step in range(1, horizon):
            k = i + step
            if closes[k] <= sl_px:
                exit_px = opens[k + 1]
                exit_idx = k + 1
                outcome = "SL_EOD"
                break

        net_ret[i] = (exit_px / entry) - 1.0 - cost_pct
        hold_days[i] = exit_idx - i
        exit_dates[i] = dates[exit_idx]
        outcomes[i] = outcome

    df["y"] = y
    df["excess_ret"] = excess_ret
    df["net_ret"] = net_ret
    df["hold_days"] = hold_days
    df["exit_date"] = exit_dates
    df["outcome"] = outcomes
    return df


def build_dataset(horizon: int, sl_atr: float, min_sl: float, max_sl: float,
                  cost_pct: float, include_labels: bool = True) -> pd.DataFrame:
    reg_df, n_open_map, n_close_map = load_regime_table()
    frames = []

    for sym in SYMBOLS:
        df = load_daily(sym)
        c, o, h, l, v = df["close"], df["open"], df["high"], df["low"], df["volume"]
        prev_c = c.shift(1)

        df["symbol"] = sym
        df["sector_id"] = SECTOR_MAP[sym]
        df["ret_1d"] = c.pct_change(1).clip(-0.15, 0.15)
        df["ret_5d"] = c.pct_change(5).clip(-0.30, 0.30)
        df["ret_20d"] = c.pct_change(20).clip(-0.50, 0.50)

        ema20 = c.ewm(span=20, adjust=False).mean()
        ema50 = c.ewm(span=50, adjust=False).mean()
        ema200 = c.ewm(span=200, adjust=False).mean()
        df["above_ema50"] = c > ema50
        df["above_ema200"] = c > ema200

        tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        df["atr_pct_14"] = (tr.rolling(14).mean() / c).clip(0.004, 0.15)
        atr = df["atr_pct_14"]

        df["ret_1d_norm"] = (df["ret_1d"] / atr).clip(-6.0, 6.0)
        df["ret_5d_norm"] = (df["ret_5d"] / atr).clip(-10.0, 10.0)
        df["ret_20d_norm"] = (df["ret_20d"] / atr).clip(-15.0, 15.0)
        df["dist_ema20_norm"] = ((c / ema20 - 1.0) / atr).clip(-10.0, 10.0)
        df["dist_ema50_norm"] = ((c / ema50 - 1.0) / atr).clip(-15.0, 15.0)
        df["dist_ema200_norm"] = ((c / ema200 - 1.0) / atr).clip(-20.0, 20.0)

        df["rsi_14"] = compute_rsi(c, 14)
        lo20 = l.rolling(20).min()
        hi20 = h.rolling(20).max()
        df["pos_20d"] = ((c - lo20) / (hi20 - lo20).replace(0, np.nan)).clip(0.0, 1.0)
        df["vol_ratio_20"] = (v / v.rolling(20).mean().replace(0, np.nan)).clip(0.0, 10.0)

        df = df.merge(reg_df, on="date", how="left")
        df["rs_nifty_5d"] = (df["ret_5d"] - df["nifty_ret_5d"]).clip(-0.30, 0.30)
        df["rs_nifty_20d"] = (df["ret_20d"] - df["nifty_ret_20d"]).clip(-0.50, 0.50)

        if include_labels:
            df = label_swing(df, n_open_map, n_close_map, horizon, sl_atr, min_sl, max_sl, cost_pct)
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    for col in CS_RANK_BASE:
        full[f"cs_rank_{col}"] = full.groupby("date")[col].rank(pct=True)
    return full.sort_values(["date", "symbol"]).reset_index(drop=True)


def decay_weights(dates: pd.Series, half_life_years: float) -> np.ndarray:
    age_days = (dates.max() - dates).dt.days.to_numpy(dtype=float)
    return np.power(0.5, age_days / (365.25 * half_life_years))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def apply_calibrator(raw_p: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    z = coef * logit(raw_p) + intercept
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def fit_fold(train_df: pd.DataFrame, half_life: float):
    unique_dates = np.sort(train_df["date"].unique())
    split_idx = int(len(unique_dates) * 0.82)
    cal_start = unique_dates[split_idx]

    fit_part = train_df[train_df["exit_date"] < cal_start]
    cal_part = train_df[train_df["date"] >= cal_start]

    w_fit = decay_weights(fit_part["date"], half_life)
    train_ds = lgb.Dataset(
        fit_part[FEATURE_COLS],
        label=fit_part["y"].astype(int),
        weight=w_fit,
        categorical_feature=["sector_id"],
        free_raw_data=False,
    )
    val_ds = lgb.Dataset(
        cal_part[FEATURE_COLS],
        label=cal_part["y"].astype(int),
        reference=train_ds,
        categorical_feature=["sector_id"],
        free_raw_data=False,
    )

    # Shallow, heavily regularized trees to prevent memorization
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.02,
        "max_depth": 3,
        "num_leaves": 7,
        "min_child_samples": 400,
        "subsample": 0.75,
        "subsample_freq": 1,
        "colsample_bytree": 0.55,
        "reg_alpha": 5.0,
        "reg_lambda": 15.0,
        "seed": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    booster = lgb.train(
        params,
        train_ds,
        num_boost_round=1000,
        valid_sets=[val_ds],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    raw_cal = booster.predict(cal_part[FEATURE_COLS], num_iteration=booster.best_iteration)
    calibrator = LogisticRegression(C=2.0)
    calibrator.fit(logit(raw_cal).reshape(-1, 1), cal_part["y"].astype(int))
    return booster, float(calibrator.coef_[0][0]), float(calibrator.intercept_[0])


def simulate_portfolio(df: pd.DataFrame, eligible_mask: pd.Series, score_col: str,
                       max_pos: int = 5, top_k_per_day: int | None = None) -> pd.DataFrame:
    sub = df[eligible_mask].copy()
    if sub.empty:
        return pd.DataFrame(columns=df.columns)

    open_pos: dict[str, pd.Timestamp] = {}
    chosen = []

    for dt, grp in sub.groupby("date", sort=True):
        # Release positions strictly exited before today
        open_pos = {sym: ex_dt for sym, ex_dt in open_pos.items() if ex_dt >= dt}
        slots = max_pos - len(open_pos)
        if slots <= 0:
            continue

        cands = grp.sort_values(score_col, ascending=False)
        if top_k_per_day is not None:
            cands = cands.head(top_k_per_day)

        for row in cands.itertuples(index=False):
            if slots <= 0:
                break
            if row.symbol in open_pos:
                continue
            chosen.append(row)
            open_pos[row.symbol] = pd.Timestamp(row.exit_date)
            slots -= 1

    return pd.DataFrame(chosen) if chosen else pd.DataFrame(columns=df.columns)


def summarize(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"n": 0, "win": 0.0, "avg_net": 0.0, "avg_ex": 0.0, "sum_net": 0.0, "pf": 0.0}
    r = trades["net_ret"].to_numpy()
    ex = trades["excess_ret"].to_numpy()
    wins = r[r > 0].sum()
    losses = -r[r < 0].sum()
    pf = float(wins / losses) if losses > 0 else float("inf")
    return {
        "n": int(len(r)),
        "win": float((r > 0).mean() * 100),
        "avg_net": float(r.mean() * 100),
        "avg_ex": float(np.nanmean(ex) * 100),
        "sum_net": float(r.sum() * 100),
        "pf": pf,
    }


def score_latest(args, cost_pct: float) -> None:
    meta_path = MODEL_DIR / "swing_meta.json"
    model_path = MODEL_DIR / "swing_lgb.txt"
    if not (meta_path.exists() and model_path.exists()):
        raise FileNotFoundError("Train the model first: python train_swing.py")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(model_path))
    full = build_dataset(
        meta["horizon"], meta["sl_atr"], meta["min_sl"], meta["max_sl"],
        cost_pct, include_labels=False,
    )
    latest = full.sort_values("date").groupby("symbol", as_index=False).tail(1)
    raw_p = booster.predict(latest[meta["features"]])
    prob = apply_calibrator(raw_p, meta["cal_coef"], meta["cal_intercept"])
    latest = latest.assign(prob=prob).sort_values("prob", ascending=False).reset_index(drop=True)

    r0 = latest.iloc[0]
    regime_str = "OPEN (LONG OK)" if bool(r0["regime_ok"]) else ("KILL-SWITCH" if bool(r0["kill_switch"]) else "DEFENSIVE (NO LONGS)")
    b1 = f"{r0['brent_ret_1d']*100:+.2f}%" if pd.notna(r0["brent_ret_1d"]) else "n/a"
    print(f"\nSwing v3 Ranking as of {r0['date'].date()} | Regime: {regime_str}")
    print(f"Nifty>EMA50={bool(r0['nifty_above_ema50'])} | VIX={r0['vix_close']:.2f} | Brent1d={b1} | H={meta['horizon']}d EOD-SL={meta['sl_atr']}xATR")
    print(f"{'RK':>2s} {'SYMBOL':10s} {'CLOSE':>9s} {'ATR%':>6s} {'SL%':>6s} {'P(>NIF)':>8s} {'RSI14':>6s} {'RS20D':>7s} {'SIGNAL':>12s}")
    print("-" * 76)
    for idx, r in enumerate(latest.itertuples(index=False), start=1):
        sl_pct = float(np.clip(meta["sl_atr"] * r.atr_pct_14, meta["min_sl"], meta["max_sl"]))
        if not r.regime_ok:
            sig = "WAIT_REGIME"
        elif idx <= meta["top_k"] and r.prob >= 0.50:
            sig = "LONG_WATCH"
        elif idx >= len(latest) - 2:
            sig = "WEAK"
        else:
            sig = "NEUTRAL"
        print(
            f"{idx:2d} {r.symbol:10s} {r.close:9.2f} {r.atr_pct_14*100:5.2f}% "
            f"-{sl_pct*100:4.1f}% {r.prob:8.3f} {r.rsi_14:6.1f} {r.rs_nifty_20d*100:+6.1f}% {sig:>12s}"
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--sl-atr", type=float, default=2.5)
    p.add_argument("--min-sl", type=float, default=0.030)
    p.add_argument("--max-sl", type=float, default=0.100)
    p.add_argument("--max-pos", type=int, default=5)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--capital", type=float, default=20000.0)
    p.add_argument("--slippage-bps", type=float, default=5.0)
    p.add_argument("--half-life", type=float, default=4.0)
    p.add_argument("--start-test-year", type=int, default=2022)
    p.add_argument("--score-latest", action="store_true")
    args = p.parse_args()

    cost_pct = zerodha_delivery_cost_pct(args.capital, args.slippage_bps)
    if args.score_latest:
        score_latest(args, cost_pct)
        return

    print(
        f"Building 10y swing dataset (v3 Market-Neutral) | H={args.horizon}d "
        f"EOD-SL={args.sl_atr:.1f}xATR | MaxPos={args.max_pos} | CNC cost={cost_pct*100:.3f}%"
    )
    full = build_dataset(
        args.horizon, args.sl_atr, args.min_sl, args.max_sl, cost_pct, include_labels=True
    )
    labeled = full.dropna(subset=["y", "net_ret", "excess_ret", "dist_ema200_norm"]).copy()
    labeled["year"] = labeled["date"].dt.year
    print(f"Labeled rows: {len(labeled):,d} | Date range: {labeled['date'].min().date()} -> {labeled['date'].max().date()}")
    print(
        f"Base P(beat Nifty): {labeled['y'].mean()*100:.2f}% | "
        f"Unfiltered avg net: {labeled['net_ret'].mean()*100:+.3f}% | "
        f"Regime-OK share: {labeled['regime_ok'].mean()*100:.1f}%\n"
    )

    test_years = sorted(y for y in labeled["year"].unique() if y >= args.start_test_year)
    oof_parts = []
    gain_accum = np.zeros(len(FEATURE_COLS))

    print(f"{'YEAR':6s} {'ROWS':>6s} {'AUC':>6s} {'BRIER':>7s} {'Q5-Q1_EX%':>10s} {'TRADES':>7s} {'WIN%':>7s} {'AVG_NET%':>9s} {'PF':>6s}")
    print("-" * 74)

    for yr in test_years:
        test_df = labeled[labeled["year"] == yr].copy()
        test_start = test_df["date"].min()
        # Exact leak-free purge: no training trade can exit on or after test_start
        train_df = labeled[labeled["exit_date"] < test_start]
        if len(train_df) < 5000 or len(test_df) < 100:
            continue

        booster, coef, intercept = fit_fold(train_df, args.half_life)
        raw_p = booster.predict(test_df[FEATURE_COLS], num_iteration=booster.best_iteration)
        test_df["prob"] = apply_calibrator(raw_p, coef, intercept)
        test_df["day_rank"] = test_df.groupby("date")["prob"].rank(ascending=False, method="first")
        oof_parts.append(test_df)
        gain_accum += booster.feature_importance(importance_type="gain")

        auc = roc_auc_score(test_df["y"], test_df["prob"])
        brier = brier_score_loss(test_df["y"], test_df["prob"])
        q = pd.qcut(test_df["prob"], 5, labels=False, duplicates="drop")
        q_spread = (test_df.loc[q == q.max(), "excess_ret"].mean() - test_df.loc[q == q.min(), "excess_ret"].mean()) * 100

        tr = simulate_portfolio(
            test_df, test_df["regime_ok"] & (test_df["prob"] >= 0.50),
            score_col="prob", max_pos=args.max_pos, top_k_per_day=args.top_k,
        )
        st = summarize(tr)
        print(
            f"{yr:<6d} {len(test_df):6d} {auc:6.3f} {brier:7.4f} {q_spread:+9.3f}% "
            f"{st['n']:7d} {st['win']:6.1f}% {st['avg_net']:+8.3f}% {st['pf']:6.2f}"
        )

    oof = pd.concat(oof_parts, ignore_index=True)

    # 1) Pure stock-selection monotonicity check (Q1 worst -> Q5 best, all OOS rows)
    oof["quintile"] = oof.groupby("date")["prob"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    )
    print("\nDaily Cross-Sectional Quintile Monotonicity (OOS 2022-2026, all days):")
    print(f"{'QUINT':>6s} {'ROWS':>7s} {'P(>NIF)':>8s} {'BEAT_NIF%':>10s} {'AVG_EX%':>9s} {'AVG_NET%':>9s}")
    for q_val, grp in oof.groupby("quintile", observed=False):
        print(
            f"  Q{int(q_val):<3d} {len(grp):7d} {grp['prob'].mean():8.3f} "
            f"{grp['y'].mean()*100:9.2f}% {grp['excess_ret'].mean()*100:+8.3f}% {grp['net_ret'].mean()*100:+8.3f}%"
        )

    # 2) Head-to-head benchmark vs dumb rules (exact same portfolio cap, regime gate, & CNC cost)
    print(f"\nHead-to-Head OOS Benchmark (2022-2026 | Max {args.max_pos} open positions | Zerodha CNC cost):")
    print(f"{'STRATEGY':36s} {'TRADES':>7s} {'WIN%':>7s} {'AVG_NET%':>9s} {'AVG_EX%':>8s} {'SUM_NET%':>9s} {'PF':>6s}")
    print("-" * 88)

    oof["inv_rsi"] = -oof["rsi_14"]
    oof["rand_tie"] = np.random.default_rng(42).random(len(oof))

    strategies = [
        ("Baseline 0: Random + Regime Gate", oof["regime_ok"], "rand_tie", None),
        ("Rule A: C>EMA200 & RSI<45 + Regime", oof["regime_ok"] & oof["above_ema200"] & (oof["rsi_14"] < 45), "inv_rsi", 3),
        ("Rule B: C>EMA50 & Top-3 20d Mom", oof["regime_ok"] & oof["above_ema50"], "ret_20d", 3),
        ("ML v3: Top-3 (No Regime Gate)", oof["prob"] >= 0.50, "prob", 3),
        ("ML v3: Top-3 + Regime Gate", oof["regime_ok"] & (oof["prob"] >= 0.50), "prob", 3),
        ("ML v3: Top-2 + Regime Gate", oof["regime_ok"] & (oof["prob"] >= 0.50), "prob", 2),
        ("ML v3: Bottom-3 (Inverse Check)", oof["regime_ok"], "prob_inv", 3),
    ]
    oof["prob_inv"] = -oof["prob"]

    ml_best_trades = None
    for name, mask, scol, topk in strategies:
        tr = simulate_portfolio(oof, mask, score_col=scol, max_pos=args.max_pos, top_k_per_day=topk)
        st = summarize(tr)
        if name == "ML v3: Top-3 + Regime Gate":
            ml_best_trades = tr
        print(
            f"{name:36s} {st['n']:7d} {st['win']:6.1f}% {st['avg_net']:+8.3f}% "
            f"{st['avg_ex']:+7.3f}% {st['sum_net']:+8.1f}% {st['pf']:6.2f}"
        )

    print("\nPer-stock OOS breakdown (ML v3: Top-3 + Regime Gate):")
    rows = []
    for sym in SYMBOLS:
        st = summarize(ml_best_trades[ml_best_trades["symbol"] == sym])
        rows.append((sym, st["n"], st["win"], st["avg_net"], st["avg_ex"], st["pf"]))
    rows.sort(key=lambda x: x[3], reverse=True)
    for sym, n_t, wr, avg_n, avg_ex, pf in rows:
        print(f"  {sym:10s} trades={n_t:3d}  win={wr:5.1f}%  avg_net={avg_n:+6.3f}%  avg_ex={avg_ex:+6.3f}%  PF={pf:5.2f}")

    imp = sorted(zip(FEATURE_COLS, gain_accum), key=lambda x: x[1], reverse=True)[:12]
    print("\nTop 12 features by gain (stock-specific only):")
    for feat, g in imp:
        print(f"  {feat:22s} {g:10.1f}")

    final_booster, final_coef, final_intercept = fit_fold(labeled, args.half_life)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    final_booster.save_model(str(MODEL_DIR / "swing_lgb.txt"), num_iteration=final_booster.best_iteration)
    oof.to_parquet(MODEL_DIR / "swing_oof_predictions.parquet", index=False)

    meta = {
        "version": 3,
        "target": "excess_over_nifty",
        "features": FEATURE_COLS,
        "sector_map": SECTOR_MAP,
        "horizon": args.horizon,
        "sl_atr": args.sl_atr,
        "min_sl": args.min_sl,
        "max_sl": args.max_sl,
        "max_pos": args.max_pos,
        "top_k": args.top_k,
        "cost_pct": cost_pct,
        "cal_coef": final_coef,
        "cal_intercept": final_intercept,
        "trained_through": str(labeled["date"].max().date()),
        "oos_auc": float(roc_auc_score(oof["y"], oof["prob"])),
        "oos_brier": float(brier_score_loss(oof["y"], oof["prob"])),
    }
    (MODEL_DIR / "swing_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved model -> {MODEL_DIR / 'swing_lgb.txt'}")
    print(f"Saved meta  -> {MODEL_DIR / 'swing_meta.json'}")


if __name__ == "__main__":
    main()