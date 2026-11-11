"""Step 6: backtest of every strategy, net of transaction costs.

Run from the project root:
    python -m src.backtest                   # all strategies not yet computed, then the summary
    python -m src.backtest pca_cap10 ggr_uncapped   # only some strategies
    python -m src.backtest --summary         # only rebuild the summary from saved strategies
Strategies (name -> rule):
    ggr_uncapped      GGR distance pairs, every signal when flat, exit at convergence (no cap)
    pca_uncapped      PCA + k-means pairs, same trading rule
    pca_cap{h}        PCA + k-means pairs, same rule but a trade is closed after at most h days
    ml_{model}_{h}_p{pct}   PCA + k-means pairs, a signal is taken only if the model's probability exceeds pct%,
                      trade closed at convergence or after at most h days
A trade belongs to the test period if it opens on or after test_start. Every trade is charged the cost
when it opens; the cost grid is applied afterwards to the saved daily gross returns and trade entries.
"""
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.gatev import load_country
from src.utils import ROOT, load_config

CACHE = ROOT / "results" / "backtest_cache"


def build_pair_windows(cfg):
    """For every selected pair and window: normalised indices and spread over the trading window (same arithmetic as gatev.py)."""
    b = cfg["benchmark_gatev"]
    sel = pd.read_csv(ROOT / "results" / "pca_selected_pairs.csv")
    out = []
    for country in cfg["data"]["countries"]:
        ret, _, _ = load_country(country, ROOT / cfg["data"]["clean_dir"])
        dates = ret.index
        for r in sel[sel.country == country].itertuples():
            f_start = pd.Timestamp(r.formation_start)
            f_end = f_start + pd.DateOffset(months=b["formation_months"])
            t_end = f_end + pd.DateOffset(months=b["trading_months"])
            fm, tm = (dates >= f_start) & (dates < f_end), (dates >= f_end) & (dates < t_end)
            pair = ret.loc[:, [r.ticker_a, r.ticker_b]]
            rf = pair[fm].iloc[1:].fillna(0.0)
            fa = np.concatenate([[1.0], (1 + rf[r.ticker_a]).cumprod().to_numpy()])
            fb = np.concatenate([[1.0], (1 + rf[r.ticker_b]).cumprod().to_numpy()])
            tr = pair[tm]
            ia = fa[-1] * (1 + tr[r.ticker_a].fillna(0.0)).cumprod().to_numpy()
            ib = fb[-1] * (1 + tr[r.ticker_b].fillna(0.0)).cumprod().to_numpy()
            out.append({"method": r.method, "country": country, "fstart": str(r.formation_start), "rank": r.rank,
                        "a": r.ticker_a, "b": r.ticker_b, "sigma": float(np.std(fa - fb, ddof=1)),
                        "ia": ia, "ib": ib, "d": ia - ib, "tdates": tr.index.to_numpy()})
        print(f"{country}: pair windows built", flush=True)
    return out


def simulate(pw, entry_std, p_arr, p_min, cap, test_start):
    """One pair over one trading window. Returns daily P&L increments and entries (dev and test), and the trades."""
    d, ia, ib, n = pw["d"], pw["ia"], pw["ib"], len(pw["d"])
    inc = {False: np.zeros(n), True: np.zeros(n)}      # keyed by "trade opens in the test period"
    ent = {False: np.zeros(n), True: np.zeros(n)}
    trades, t_min = [], 0
    for t in np.flatnonzero(np.abs(d[:-1]) > entry_std * pw["sigma"]):
        if t < t_min:
            continue
        s, e = np.sign(d[t]), t + 1
        if d[e] * s <= 0:                                # spread already crossed zero: the GGR rule does not open
            continue
        if p_arr is not None and not p_arr[t] > p_min:   # the model does not want this trade
            continue
        pos = -s                                         # spread > 0: first stock is rich, short it and long the other
        limit = n - 1 if cap is None else min(e + cap, n - 1)
        u = e + 1
        while u < limit and d[u] * s > 0:
            u += 1
        u = min(u, limit)
        is_test = bool(pw["tdates"][e] >= test_start)
        c_prev = 0.0
        for v in range(e + 1, u + 1):
            c = pos * ((ia[v] / ia[e] - 1) - (ib[v] / ib[e] - 1))
            inc[is_test][v] += c - c_prev
            c_prev = c
        ent[is_test][e] += 1
        trades.append((pw["country"], pw["fstart"], pw["a"], pw["b"], str(pw["tdates"][e])[:10], u - e, c_prev, is_test))
        t_min = u + 1
    return inc, ent, trades


def parse(name):
    """Strategy name -> (pair method, cap in days or None, model, threshold)."""
    if name == "ggr_uncapped":
        return "ggr", None, None, None
    if name == "pca_uncapped":
        return "pca_kmeans", None, None, None
    if name == "pca_dualclass":                         # exploratory: PCA + k-means pairs that are (probable) dual-class, no cap
        return "pca_kmeans", None, None, None
    if name.startswith("pca_cap"):
        return "pca_kmeans", int(name[7:]), None, None
    parts = name.split("_")                              # ml, model (may contain "_"), horizon, p{pct}
    return "pca_kmeans", int(parts[-2]), "_".join(parts[1:-2]), int(parts[-1][1:]) / 100


def load_predictions(cfg, walk_forward=False):
    pred = pd.read_csv(ROOT / "results" / ("ml_wf_predictions.csv.gz" if walk_forward else "ml_test_predictions.csv.gz"))
    pred["formation_start"] = pred["formation_start"].astype(str)
    return {k: g for k, g in pred.groupby(["country", "formation_start", "ticker_a", "ticker_b"])}


def run_strategy(name, cfg, windows, preds):
    method, cap, model, thr = parse(name)
    kinds = None
    if name == "pca_dualclass":
        sel = pd.read_csv(ROOT / "results" / "pca_selected_pairs.csv")
        sel = sel[(sel.method == "pca_kmeans") & sel.kind.isin(["verified_dual_class", "probable_dual_class"])]
        kinds = set(zip(sel.country, sel.formation_start.astype(str), sel.ticker_a, sel.ticker_b))
    test_start = np.datetime64(cfg["split"]["test_start"])
    col = f"p_{model}_{cap}" if model else None
    port, trades = {}, []
    for pw in windows:
        if pw["method"] != method:
            continue
        if kinds is not None and (pw["country"], pw["fstart"], pw["a"], pw["b"]) not in kinds:
            continue
        p_arr = None
        if model:
            p_arr = np.full(len(pw["d"]), np.nan)
            g = preds.get((pw["country"], pw["fstart"], pw["a"], pw["b"]))
            if g is not None:
                p_arr[g["days_in_trading"].to_numpy()] = g[col].to_numpy()
        inc, ent, tr = simulate(pw, cfg["benchmark_gatev"]["entry_threshold_std"], p_arr, thr, cap, test_start)
        key = (pw["country"], pw["fstart"])
        acc = port.setdefault(key, {"tdates": pw["tdates"], "n": 0, **{k: np.zeros(len(pw["d"])) for k in
                                                                       ("g_dev", "g_test", "e_dev", "e_test")}})
        acc["n"] += 1
        acc["g_dev"] += inc[False]; acc["g_test"] += inc[True]; acc["e_dev"] += ent[False]; acc["e_test"] += ent[True]
        trades += tr
    daily = {}
    for country in cfg["data"]["countries"]:
        frames = [pd.DataFrame({k: acc[k] / acc["n"] for k in ("g_dev", "g_test", "e_dev", "e_test")},
                               index=pd.DatetimeIndex(acc["tdates"]))
                  for (c, _), acc in port.items() if c == country]
        daily[country] = pd.concat(frames).groupby(level=0).mean()      # mean over the portfolios active each day
    tdf = pd.DataFrame(trades, columns=["country", "fstart", "a", "b", "entry", "days", "gross_pnl", "is_test"])
    pd.to_pickle({"daily": daily, "trades": tdf}, CACHE / f"{name}.pkl")
    return tdf


def all_strategies(cfg):
    names = ["ggr_uncapped", "pca_uncapped", "pca_dualclass"] + [f"pca_cap{h}" for h in cfg["labels"]["horizons_days"]]
    for m in cfg["backtest"]["models"]:
        for h in cfg["labels"]["horizons_days"]:
            for pct in cfg["backtest"]["probability_thresholds"]:
                names.append(f"ml_{m}_{h}_p{int(round(pct * 100))}")
    if (ROOT / "results" / "ml_wf_predictions.csv.gz").exists():       # step 7b extension
        for m in cfg["robustness"]["walk_forward_models"]:
            for h in cfg["labels"]["horizons_days"]:
                for pct in cfg["backtest"]["probability_thresholds"]:
                    names.append(f"mlwf_{m}_{h}_p{int(round(pct * 100))}")
    return names


def pooled_series(daily, period, cfg):
    """Equal-weight mean over countries of gross return and entries, restricted to the period's dates."""
    sfx = "test" if period == "test" else "dev"
    g = pd.concat({c: d[f"g_{sfx}"] for c, d in daily.items()}, axis=1).mean(axis=1)
    e = pd.concat({c: d[f"e_{sfx}"] for c, d in daily.items()}, axis=1).mean(axis=1)
    lo, hi = pd.Timestamp(cfg["split"]["test_start"]), pd.Timestamp(cfg["split"]["development_end"])
    keep = g.index >= lo if period == "test" else g.index <= hi
    return g[keep], e[keep]


def stats_row(g, e, cost_bps, lags):
    r = (g - cost_bps / 1e4 * e).dropna()
    mu, sd = r.mean(), r.std(ddof=1)
    t_nw = sm.OLS(r.to_numpy(), np.ones(len(r))).fit(cov_type="HAC", cov_kwds={"maxlags": lags}).tvalues[0]
    return {"n_days": len(r), "ann_mean": mu * 252, "ann_vol": sd * np.sqrt(252), "sharpe": mu / sd * np.sqrt(252),
            "t_newey_west": t_nw}


def summarise(cfg):
    rows, by_country, check = [], [], []
    for path in sorted(CACHE.glob("*.pkl")):
        if path.stem == "pair_windows":
            continue
        res = pd.read_pickle(path)
        daily, tdf, name = res["daily"], res["trades"], path.stem
        for period in ("development", "test"):
            g, e = pooled_series(daily, period, cfg)
            sub = tdf[tdf.is_test == (period == "test")]
            if name.startswith(("ml_", "mlwf_")) and period == "development":
                continue                                   # ML strategies are trained on the development period: in-sample
            for c in cfg["backtest"]["cost_grid_bps"]:
                row = {"strategy": name, "period": period, "cost_bps": c, "n_trades": len(sub),
                       "break_even_bps": 1e4 * sub.gross_pnl.mean() if len(sub) else np.nan}
                row.update(stats_row(g, e, c, cfg["backtest"]["newey_west_lags"]))
                rows.append(row)
        for country, d in daily.items():
            for period in ("test",):
                keep = d.index >= pd.Timestamp(cfg["split"]["test_start"])
                for c in (0, cfg["backtest"]["cost_anchor_bps"]):
                    row = {"strategy": name, "country": country, "cost_bps": c,
                           "n_trades": int(((tdf.country == country) & tdf.is_test).sum())}
                    row.update(stats_row(d["g_test"][keep], d["e_test"][keep], c, cfg["backtest"]["newey_west_lags"]))
                    by_country.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "backtest_summary.csv", index=False)
    pd.DataFrame(by_country).to_csv(ROOT / "results" / "backtest_by_country_test.csv", index=False)
    return out


def check_against_earlier(cfg):
    """With cap=None and no model, gross dev + test increments must equal the series of steps 3 and 4."""
    for name, f in (("ggr_uncapped", "gatev_daily_returns_gross_primary.csv"), ("pca_uncapped", "pca_daily_returns_gross.csv")):
        path = CACHE / f"{name}.pkl"
        if not path.exists():
            continue
        daily = pd.read_pickle(path)["daily"]
        old = pd.read_csv(ROOT / "results" / f, index_col=0, parse_dates=True)
        worst = 0.0
        for c, d in daily.items():
            new = (d["g_dev"] + d["g_test"]).reindex(old.index)
            ref = old[c] if c in old.columns else old.iloc[:, list(daily).index(c)]
            worst = max(worst, float((new - ref).abs().max()))
        print(f"check {name}: largest daily difference vs earlier series = {worst:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("strategies", nargs="*")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    CACHE.mkdir(parents=True, exist_ok=True)
    if not args.summary:
        wp = CACHE / "pair_windows.pkl"
        if wp.exists():
            windows = pd.read_pickle(wp)
        else:
            windows = build_pair_windows(cfg)
            pd.to_pickle(windows, wp)
        names = args.strategies or all_strategies(cfg)
        preds = {}
        for name in names:
            if (CACHE / f"{name}.pkl").exists():
                continue
            walk_forward = name.startswith("mlwf_")
            if name.startswith("ml") and walk_forward not in preds:
                preds[walk_forward] = load_predictions(cfg, walk_forward)
            tdf = run_strategy(name, cfg, windows, preds.get(walk_forward))
            print(f"{name}: {len(tdf)} trades", flush=True)
    check_against_earlier(cfg)
    out = summarise(cfg)
    print(out[(out.cost_bps.isin([0, cfg["backtest"]["cost_anchor_bps"]]))].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
