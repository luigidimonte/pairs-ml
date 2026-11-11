"""Secondary result of task D: recovery of the EXTENDED set of verified dual-class pairs.

The main recovery result stays the one of the 19 original pairs (src/pca_kmeans.py, results/pca_recovery_by_pair.csv).
This script repeats the same per-window computation for data/dual_class_pairs_extended.csv
(the 19 pairs plus 37 pairs verified on official sources in task D).
Caveat, reported in docs/REPORT.md: the 37 added pairs were found by the method itself
(results/probable_dual_class_candidates.csv), so their recovery rate is biased upwards.

It reuses the frozen functions of src/gatev.py and src/pca_kmeans.py without changing them.
Run from the project root:   python -m src.recovery_extended
Each country-window is saved in results/recovery_ext_cache/, so an interrupted run can be restarted.
Outputs: results/recovery_extended_by_pair.csv and results/recovery_extended_summary.csv.
"""
import numpy as np
import pandas as pd

from src.gatev import eligible_and_index, load_country, ssd_matrix, top_pairs
from src.pca_kmeans import cluster_stocks
from src.utils import ROOT, load_config, set_seed


def windows(dates, b):
    """Monthly formation starts, exactly as in gatev.py and pca_kmeans.py."""
    start = pd.Timestamp(dates[0].year, dates[0].month, 1)
    if start < dates[0]:
        start += pd.DateOffset(months=1)
    while True:
        f_end = start + pd.DateOffset(months=b["formation_months"])
        t_end = f_end + pd.DateOffset(months=b["trading_months"])
        if t_end > dates[-1] + pd.Timedelta(days=1):
            return
        f_mask, t_mask = (dates >= start) & (dates < f_end), (dates >= f_end) & (dates < t_end)
        if f_mask.sum() >= 200 and t_mask.sum() >= 100:
            yield start, f_mask
        start += pd.DateOffset(months=1)


def main():
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    b, p = cfg["benchmark_gatev"], cfg["pca_kmeans"]
    ru, liq = cfg["universe"]["returns_error_rule"], cfg["universe"]["liquidity_filter"]["drop_bottom_fraction"]
    pairs = pd.read_csv(ROOT / cfg["data"]["pairs_file_extended"])
    cache = ROOT / "results" / "recovery_ext_cache"
    cache.mkdir(exist_ok=True)
    rows = []
    for country in cfg["data"]["countries"]:
        truth = pairs[pairs.country == country]
        ret, close, vol = load_country(country, ROOT / cfg["data"]["clean_dir"])
        for start, f in windows(ret.index, b):
            part = cache / f"{country}_{start.date()}.csv"
            if part.exists():
                rows.append(pd.read_csv(part))
                continue
            cols, idx = eligible_and_index(ret[f], close[f], vol[f], liq, ru["max_up"], ru["max_down"])
            w = []
            if idx is not None:
                labels, _, k, _ = cluster_stocks(ret[f], cols, p, cfg["project"]["seed"])
                ssd = ssd_matrix(idx)
                same = labels[:, None] == labels[None, :]
                pca_set = {frozenset(x[:2]) for x in top_pairs(ssd, cols, b["n_pairs"], mask=same)}
                ggr_set = {frozenset(x[:2]) for x in top_pairs(ssd, cols, b["n_pairs"])}
                chance = float(((np.bincount(labels) / len(labels)) ** 2).sum())   # two random stocks in one cluster
                pos = {c: i for i, c in enumerate(cols)}
                for r in truth.itertuples():
                    if r.ticker_A in pos and r.ticker_B in pos:
                        fs = frozenset((r.ticker_A, r.ticker_B))
                        w.append({"country": country, "formation_start": str(start.date()), "company": r.company,
                                  "ticker_A": r.ticker_A, "ticker_B": r.ticker_B, "group": r.group,
                                  "pair_type": r.pair_type, "foreign_listing": r.foreign_listing,
                                  "same_cluster": bool(same[pos[r.ticker_A], pos[r.ticker_B]]),
                                  "in_pca_top": fs in pca_set, "in_ggr_top": fs in ggr_set, "chance_same_cluster": chance})
            w = pd.DataFrame(w, columns=["country", "formation_start", "company", "ticker_A", "ticker_B", "group", "pair_type",
                                         "foreign_listing", "same_cluster", "in_pca_top", "in_ggr_top", "chance_same_cluster"])
            w.to_csv(part, index=False)
            rows.append(w)
            print(f"{country} {start.date()}: {len(w)} truth pairs eligible", flush=True)
    df = pd.concat(rows, ignore_index=True)
    by_pair = (df.groupby(["country", "company", "ticker_A", "ticker_B", "group", "pair_type", "foreign_listing"])
                 .agg(windows_both_eligible=("same_cluster", "size"), same_cluster=("same_cluster", "mean"),
                      chance_same_cluster=("chance_same_cluster", "mean"), selected_pca_kmeans=("in_pca_top", "mean"),
                      selected_ggr=("in_ggr_top", "mean")).reset_index())
    by_pair.to_csv(ROOT / "results" / "recovery_extended_by_pair.csv", index=False)
    # summary over pair-windows: primary (19 original), the 37 added (biased, found by the method), and all together
    parts = {"original_19 (primary)": df[df.group == "original_19"], "added_37 (found by the method, biased)": df[df.group == "added"],
             "all_56": df, "all_56 without foreign listing": df[~df.foreign_listing.astype(bool)]}
    summ = pd.DataFrame([{"set": name, "pairs": d.groupby(["ticker_A", "ticker_B"]).ngroups, "pair_windows": len(d),
                          "same_cluster": d.same_cluster.mean(), "chance_same_cluster": d.chance_same_cluster.mean(),
                          "selected_pca_kmeans": d.in_pca_top.mean(), "selected_ggr": d.in_ggr_top.mean()} for name, d in parts.items()])
    summ.to_csv(ROOT / "results" / "recovery_extended_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
