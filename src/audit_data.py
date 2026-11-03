"""Step 1: audit of the frozen raw data. No data is modified; the report goes to results/.

Run from the project root:  python -m src.audit_data
"""
import glob

import numpy as np
import pandas as pd

from src.utils import ROOT, load_config


def latest(prefix, raw_dir):
    """Most recent raw file for a field (close, adj_close, volume)."""
    files = sorted(glob.glob(str(raw_dir / f"{prefix}_*.csv")))
    return pd.read_csv(files[-1], index_col=0, parse_dates=True), files[-1]


def longest_flat_run(s):
    """Longest run of identical consecutive values (a stale or constant price series)."""
    s = s.dropna()
    if s.empty:
        return 0
    return int(s.groupby((s != s.shift()).cumsum()).size().max())


def ticker_report(close, adj, volume):
    rows = []
    for t in close.columns:
        s = close[t]
        first, last = s.first_valid_index(), s.last_valid_index()
        active = s.loc[first:last]
        ret = s.dropna().pct_change().dropna()
        rows.append({
            "ticker": t,
            "first_date": first.date(), "last_date": last.date(),
            "n_obs": int(s.notna().sum()),
            "missing_after_first": int(active.isna().sum()),
            "zero_volume_days": int((volume[t] == 0).sum()),
            "longest_flat_run_days": longest_flat_run(s),
            "n_abs_ret_gt_20pct": int((ret.abs() > 0.20).sum()),
            "max_abs_ret": round(float(ret.abs().max()), 3),
            "adj_over_close_first": round(float(adj[t].loc[first] / s.loc[first]), 3),
        })
    return pd.DataFrame(rows)


def pair_report(pairs, close, adj):
    rows = []
    for _, p in pairs.iterrows():
        a, b, r = p.ticker_A, p.ticker_B, p.ratio
        both = close[[a, b]].dropna().index
        rel = close.loc[both, a] / (r * close.loc[both, b])
        rel_adj = adj.loc[both, a] / (r * adj.loc[both, b])
        rows.append({
            "company": p.company, "country": p.country,
            "ticker_A": a, "ticker_B": b, "ratio": r,
            "n_common_days": len(both),
            "first_common": both.min().date(), "last_common": both.max().date(),
            "rel_close_min": round(rel.min(), 3), "rel_close_median": round(rel.median(), 3),
            "rel_close_max": round(rel.max(), 3),
            "rel_adj_min": round(rel_adj.min(), 3), "rel_adj_median": round(rel_adj.median(), 3),
            "rel_adj_max": round(rel_adj.max(), 3),
        })
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    raw = ROOT / cfg["data"]["raw_dir"]
    close, f1 = latest("close", raw)
    adj, _ = latest("adj_close", raw)
    volume, _ = latest("volume", raw)
    pairs = pd.read_csv(ROOT / cfg["data"]["pairs_file"])

    print("File:", f1.split("/")[-1])
    print("Index monotonic:", close.index.is_monotonic_increasing,
          "| duplicate dates:", int(close.index.duplicated().sum()),
          "| shape:", close.shape)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    tr = ticker_report(close, adj, volume)
    pr = pair_report(pairs, close, adj)
    tr.to_csv(out / "data_quality_tickers.csv", index=False)
    pr.to_csv(out / "data_quality_pairs.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nTickers with something to look at:")
    flag = tr[(tr.missing_after_first > 0) | (tr.zero_volume_days > 10)
              | (tr.longest_flat_run_days >= 10) | (tr.n_abs_ret_gt_20pct > 0)]
    print(flag.drop(columns=["adj_over_close_first"]).to_string(index=False))
    print("\nPairs:")
    print(pr[["company", "n_common_days", "first_common", "rel_close_min",
              "rel_close_median", "rel_close_max", "rel_adj_median"]].to_string(index=False))


if __name__ == "__main__":
    main()
