"""Scan of the whole universe for suspected one-day price errors (diagnostic only, nothing is changed).

Pattern (found on SSAB-B.ST, 29 July 2025): a daily return beyond +/- review_flag_abs_return (20%)
followed, on the stock's next trading day, by a move of opposite sign that cancels most of it.
A true price change rarely reverses the next day; a wrong single price always does.

Run from the project root:  python -m src.scan_reversals
Reads the clean universe returns and closes (data/clean, the same returns the strategies use)
and writes results/data_reversal_scan.csv, one row per candidate day, sorted by how much is cancelled.
No threshold for "almost entirely cancelled" is applied here: the column reversal_share lets the
author choose one (1.0 = the second day exactly undoes the first, above 1 = it overshoots).
"""
import numpy as np
import pandas as pd

from src.utils import ROOT, load_config


def scan_country(country, cfg):
    folder = ROOT / cfg["data"]["clean_dir"]
    ret = pd.read_csv(folder / f"universe_returns_{country}.csv.gz", index_col=0, parse_dates=True)
    close = pd.read_csv(folder / f"universe_close_{country}.csv.gz", index_col=0, parse_dates=True)
    flag = cfg["cleaning"]["review_flag_abs_return"]
    rows = []
    for t in ret.columns:
        r = ret[t].dropna()                       # the stock's own trading days
        r1, r2 = r.to_numpy()[:-1], r.to_numpy()[1:]
        hit = (np.abs(r1) > flag) & (np.sign(r2) == -np.sign(r1))
        for i in np.flatnonzero(hit):
            d, d_next = r.index[i], r.index[i + 1]
            log1, log2 = np.log1p(r1[i]), np.log1p(r2[i])
            c = close[t].dropna()
            pos = c.index.get_loc(d)
            rows.append({"country": country, "ticker": t, "date": d.date(), "next_date": d_next.date(),
                         "ret_day": r1[i], "ret_next_day": r2[i],
                         "net_two_days": np.expm1(log1 + log2),
                         "reversal_share": -log2 / log1,          # share of the first move undone by the second (log terms)
                         "close_before": c.iloc[pos - 1] if pos > 0 else np.nan,
                         "close_day": c.iloc[pos],
                         "close_next": c.iloc[pos + 1] if pos + 1 < len(c) else np.nan})
    return rows


def main():
    cfg = load_config()
    pairs = pd.read_csv(ROOT / cfg["data"]["pairs_file"])
    pair_tickers = set(pairs.ticker_A) | set(pairs.ticker_B)   # the tickers of the 19 verified pairs
    rows = []
    for country in cfg["data"]["countries"]:
        rows += scan_country(country, cfg)
        print(f"{country}: {len(rows)} candidates so far", flush=True)
    out = pd.DataFrame(rows)
    test_start = pd.Timestamp(cfg["split"]["test_start"]).date()
    out["period"] = np.where(out.date >= test_start, "test", "development")
    out["dual_class_pair_ticker"] = out.ticker.isin(pair_tickers)
    out = out.sort_values("reversal_share", key=lambda s: (s - 1).abs()).reset_index(drop=True)
    out.to_csv(ROOT / "results" / "data_reversal_scan.csv", index=False)
    print(f"\n{len(out)} candidate days written to results/data_reversal_scan.csv")


if __name__ == "__main__":
    main()
