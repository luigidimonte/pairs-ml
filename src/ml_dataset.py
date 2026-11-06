"""Step 5a: observations, labels and features for the machine-learning filter.

Run from the project root:  python -m src.ml_dataset
Observation = one signal day of one selected pair: a day on which the spread is beyond
entry_threshold_std formation standard deviations, in the trading window of a portfolio built by
PCA + k-means (results/pca_selected_pairs.csv). If the spread has crossed zero by the next day,
the GGR rule would not open the trade, so there is no observation (config require_still_diverged).
Label for horizon h: 1 if the trade (open at next day's close, close at convergence or after at
most h days) has a positive gross P&L. P&L is per 1 unit long plus 1 unit short.
Every feature uses data up to the signal day only.
"""
import numpy as np
import pandas as pd

from src.gatev import load_country
from src.utils import ROOT, load_config


def first_cross_index(d, sign):
    """nxt[i] = first index j >= i where the spread has crossed back (d*sign <= 0); len(d) if none."""
    n = len(d)
    nxt = np.full(n + 1, n)
    for i in range(n - 1, -1, -1):
        nxt[i] = i if d[i] * sign <= 0 else nxt[i + 1]
    return nxt


def pair_rows(country, fstart, a, c, ssd, ret, close, vol, cfg):
    b = cfg["benchmark_gatev"]
    dates = ret.index
    f_start = pd.Timestamp(fstart)
    f_end = f_start + pd.DateOffset(months=b["formation_months"])
    t_end = f_end + pd.DateOffset(months=b["trading_months"])
    f_mask = (dates >= f_start) & (dates < f_end)
    t_mask = (dates >= f_end) & (dates < t_end)
    ra, rb = ret[a].fillna(0.0), ret[c].fillna(0.0)
    # normalised total-return index over formation + trading, starting at 1 on the first formation day
    ia_full = (1 + ra[f_mask | t_mask].where(~f_mask[f_mask | t_mask] | (np.arange(f_mask.sum() + t_mask.sum()) > 0), 0.0)).cumprod()
    ib_full = (1 + rb[f_mask | t_mask].where(~f_mask[f_mask | t_mask] | (np.arange(f_mask.sum() + t_mask.sum()) > 0), 0.0)).cumprod()
    nf, nt = int(f_mask.sum()), int(t_mask.sum())
    IA, IB = ia_full.to_numpy(), ib_full.to_numpy()
    D = IA - IB                                             # spread, formation then trading
    sigma = float(np.std(D[:nf], ddof=1))
    if sigma == 0 or not np.isfinite(sigma):
        return []
    corr = float(np.corrcoef(ra[f_mask].iloc[1:], rb[f_mask].iloc[1:])[0, 1])
    crossings = int((np.diff(np.sign(D[:nf])) != 0).sum())
    tdates = dates[t_mask]
    d = D[nf:]
    nxt_pos, nxt_neg = first_cross_index(d, 1), first_cross_index(d, -1)
    horizons = cfg["labels"]["horizons_days"]
    rows = []
    for t in range(nt - 1):
        if abs(d[t]) <= b["entry_threshold_std"] * sigma:
            continue
        s = np.sign(d[t])
        e = t + 1
        if b["require_still_diverged"] and d[e] * s <= 0:
            continue
        pos = -s                                            # spread > 0: A is rich, short A and long B
        nxt = nxt_pos if s > 0 else nxt_neg
        u_conv = nxt[e + 1] if e + 1 <= nt else nt
        k = nf + t                                          # position of the signal day in the full series
        def back(arr, lag):
            return arr[k] / arr[k - lag] - 1 if k - lag >= 0 else np.nan
        rich, cheap = (IA, IB) if s > 0 else (IB, IA)
        chg = np.diff(D[max(0, k - 20):k + 1])
        row = {"country": country, "formation_start": f_start.date(), "ticker_a": a, "ticker_b": c,
               "signal_date": tdates[t].date(), "entry_date": tdates[e].date(),
               "abs_z": abs(d[t]) / sigma,
               "dspread_1d": (D[k] - D[k - 1]) / sigma, "dspread_5d": (D[k] - D[k - 5]) / sigma,
               "dspread_10d": (D[k] - D[k - 10]) / sigma,
               "spread_vol_20d": float(np.std(chg, ddof=1) / sigma) if len(chg) > 2 else np.nan,
               "ret_rich_5d": back(rich, 5), "ret_rich_20d": back(rich, 20),
               "ret_cheap_5d": back(cheap, 5), "ret_cheap_20d": back(cheap, 20),
               "corr_formation": corr, "ssd_formation": ssd, "crossings_formation": crossings,
               "days_in_trading": t}
        for h in horizons:
            u = int(min(e + h, u_conv, nt - 1))
            pnl = pos * ((IA[nf + u] / IA[nf + e] - 1) - (IB[nf + u] / IB[nf + e] - 1))
            row[f"exit_date_{h}"] = tdates[u].date()
            row[f"pnl_{h}"] = pnl
            row[f"y_{h}"] = int(pnl > 0)
        rows.append(row)
    return rows


def main():
    cfg = load_config()
    res = ROOT / "results"
    sel = pd.read_csv(res / "pca_selected_pairs.csv")
    sel = sel[sel.method == "pca_kmeans"]
    out = []
    for country in cfg["data"]["countries"]:
        ret, close, vol = load_country(country, ROOT / cfg["data"]["clean_dir"])
        part = sel[sel.country == country]
        for r in part.itertuples():
            out += pair_rows(country, r.formation_start, r.ticker_a, r.ticker_b, r.ssd, ret, close, vol, cfg)
        print(f"{country}: {len(out)} observations so far", flush=True)
    df = pd.DataFrame(out)
    for ctry in cfg["data"]["countries"]:
        df[f"country_{ctry}"] = (df.country == ctry).astype(int)
    df.to_csv(ROOT / "data" / "ml_dataset.csv.gz", index=False)
    print(df.shape)
    print(df[[f"y_{h}" for h in cfg["labels"]["horizons_days"]]].mean().round(3).to_dict(), "share of label 1")
    print(df.groupby(pd.to_datetime(df.signal_date).dt.year).size().to_dict())
    print("missing values per feature:\n", df[cfg["ml"]["features"]].isna().sum()[lambda x: x > 0].to_dict())


if __name__ == "__main__":
    main()
