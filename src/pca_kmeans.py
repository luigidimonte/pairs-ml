"""Step 4: PCA + k-means pair selection and recovery of the dual-class pairs.

Run from the project root:   python -m src.pca_kmeans            (all countries)
                              python -m src.pca_kmeans CH DE      (some countries)
Per country and monthly start (same windows as the GGR benchmark, src/gatev.py):
  formation window -> eligible tickers (same rules as GGR) -> PCA on standardised returns
  -> k-means (k chosen by silhouette, formation data only) -> pairs ranked by GGR distance,
  only inside a cluster -> best 20 traded with the GGR rules, gross of costs.
Every country is saved when finished: if the run stops, run it again and finished countries are skipped.
"""
import hashlib
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.gatev import (eligible_and_index, load_country, ssd_matrix, stats, top_pairs, trade_pair)
from src.utils import ROOT, load_config, set_seed


def cluster_stocks(ret_f, cols, p, seed):
    """PCA scores of standardised returns, then k-means with k chosen by silhouette."""
    r = ret_f[cols].iloc[1:].fillna(0.0)
    sd = r.std(ddof=0).replace(0, np.nan)
    x = ((r - r.mean()) / sd).fillna(0.0).T.to_numpy()          # stocks x days
    pca = PCA(n_components=p["variance_share"], svd_solver="full", random_state=seed)
    scores = pca.fit_transform(x)
    best = None
    sample = p["silhouette_sample_size"] if len(scores) > p["silhouette_sample_size"] else None
    for k in p["n_clusters_grid"]:
        if k >= len(scores):
            continue
        km = KMeans(n_clusters=k, n_init=p["kmeans_n_init"], random_state=seed).fit(scores)
        sc = silhouette_score(scores, km.labels_, sample_size=sample, random_state=seed)
        if best is None or sc > best[0]:
            best = (sc, k, km.labels_)
    return best[2], scores.shape[1], best[1], best[0]


def words(name):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).split()[:2])


def stem(sym):
    return re.split(r"[-.]", sym)[0]


def run_country(country, cfg, folder, truth, names, cache_dir):
    b, p = cfg["benchmark_gatev"], cfg["pca_kmeans"]
    ru, liq = cfg["universe"]["returns_error_rule"], cfg["universe"]["liquidity_filter"]["drop_bottom_fraction"]
    ret, close, vol = load_country(country, folder)
    dates = ret.index
    start = pd.Timestamp(dates[0].year, dates[0].month, 1)
    if start < dates[0]:
        start += pd.DateOffset(months=1)
    daily, trades, sel_rows, diag_rows, rec_rows = {}, [], [], [], []
    while True:
        f_end = start + pd.DateOffset(months=b["formation_months"])
        t_end = f_end + pd.DateOffset(months=b["trading_months"])
        if t_end > dates[-1] + pd.Timedelta(days=1):
            break
        f_mask = (dates >= start) & (dates < f_end)
        t_mask = (dates >= f_end) & (dates < t_end)
        if f_mask.sum() < 200 or t_mask.sum() < 100:
            start += pd.DateOffset(months=1)
            continue
        cache = cache_dir / f"{country}_{start.date()}.pkl"
        if cache.exists():                      # window already computed in an earlier run
            ser, w_trades, w_sel, w_diag, w_rec = pd.read_pickle(cache)
            daily[start] = ser
            trades += w_trades; sel_rows += w_sel; diag_rows += w_diag; rec_rows += w_rec
            start += pd.DateOffset(months=1)
            continue
        w_trades, w_sel, w_diag, w_rec = [], [], [], []
        cols, idx = eligible_and_index(ret[f_mask], close[f_mask], vol[f_mask], liq, ru["max_up"], ru["max_down"])
        if idx is None:
            start += pd.DateOffset(months=1)
            continue
        labels, n_comp, k, sil = cluster_stocks(ret[f_mask], cols, p, cfg["project"]["seed"])
        ssd = ssd_matrix(idx)
        same = labels[:, None] == labels[None, :]
        pca_pairs = top_pairs(ssd, cols, b["n_pairs"], mask=same)
        ggr_pairs = top_pairs(ssd, cols, b["n_pairs"])
        share = np.bincount(labels) / len(labels)
        chance = float((share ** 2).sum())      # probability that two random stocks share a cluster
        w_diag.append((country, start.date(), len(cols), n_comp, k, sil, chance))
        pos = {c: i for i, c in enumerate(cols)}
        pca_set = {frozenset(x[:2]) for x in pca_pairs}
        ggr_set = {frozenset(x[:2]) for x in ggr_pairs}
        for pair in truth[country]:
            a, c = tuple(pair)
            if a in pos and c in pos:
                w_rec.append((country, start.date(), a, c, bool(same[pos[a], pos[c]]),
                                 pair in pca_set, pair in ggr_set))
        for method, plist in (("pca_kmeans", pca_pairs), ("ggr", ggr_pairs)):
            for rank, (a, c, s) in enumerate(plist, 1):
                fs = frozenset((a, c))
                if fs in truth_all:
                    kind = "verified_dual_class"
                elif stem(a) == stem(c) or (words(names.get(a)) and words(names.get(a)) == words(names.get(c))):
                    kind = "probable_dual_class"
                else:
                    kind = "other"
                w_sel.append((country, start.date(), method, rank, a, c, s, kind))
        tr = ret.loc[t_mask]
        tdates = tr.index
        last = idx.iloc[-1]
        port = np.zeros(len(tdates))
        for rank, (a, c, s) in enumerate(pca_pairs, 1):
            sigma = float(np.std(idx[a].to_numpy() - idx[c].to_numpy(), ddof=1))
            ia = last[a] * (1 + tr[a].fillna(0.0)).cumprod().to_numpy()
            ib = last[c] * (1 + tr[c].fillna(0.0)).cumprod().to_numpy()
            inc, trs = trade_pair(ia - ib, ia, ib, sigma, b["entry_threshold_std"], b["require_still_diverged"])
            port += inc
            for e, u, days, pnl, why in trs:
                w_trades.append((country, start.date(), rank, a, c, tdates[e].date(), tdates[u].date(), days, pnl, why))
        daily[start] = pd.Series(port / b["n_pairs"], index=tdates)
        pd.to_pickle((daily[start], w_trades, w_sel, w_diag, w_rec), cache)
        trades += w_trades; sel_rows += w_sel; diag_rows += w_diag; rec_rows += w_rec
        print(f"{country} {start.date()}: {len(cols)} eligible, {n_comp} components, k={k}", flush=True)
        start += pd.DateOffset(months=1)
    strat = pd.concat(daily.values(), axis=1).mean(axis=1)
    return strat, trades, sel_rows, diag_rows, rec_rows


def main():
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    folder = ROOT / cfg["data"]["clean_dir"]
    res = ROOT / "results"
    tag = hashlib.sha1(json.dumps(cfg["pca_kmeans"], sort_keys=True, default=str).encode()).hexdigest()[:8]
    parts = res / "pca_parts" / tag      # a new folder whenever the settings change, so old runs are never mixed in
    parts.mkdir(parents=True, exist_ok=True)
    cache_dir = parts / "cache"
    cache_dir.mkdir(exist_ok=True)
    pairs = pd.read_csv(ROOT / cfg["data"]["pairs_file"])
    global truth_all
    truth = {c: {frozenset((r.ticker_A, r.ticker_B)) for r in g.itertuples()} for c, g in pairs.groupby("country")}
    truth_all = set().union(*truth.values())
    meta = pd.read_csv(ROOT / cfg["universe"]["universe_dir"] / "universe_size_filtered.csv")
    names = dict(zip(meta.symbol, meta.longName.fillna(meta.shortName)))
    countries = sys.argv[1:] or cfg["data"]["countries"]
    for country in countries:
        if (parts / f"{country}_daily.csv").exists():
            print(f"{country}: already done, skipped")
            continue
        s, tr, sel, diag, rec = run_country(country, cfg, folder, truth, names, cache_dir)
        s.to_csv(parts / f"{country}_daily.csv", header=["ret"])
        pd.DataFrame(tr, columns=["country", "formation_start", "rank", "ticker_a", "ticker_b", "entry", "exit",
                                  "days", "gross_pnl", "exit_reason"]).to_csv(parts / f"{country}_trades.csv", index=False)
        pd.DataFrame(sel, columns=["country", "formation_start", "method", "rank", "ticker_a", "ticker_b", "ssd",
                                   "kind"]).to_csv(parts / f"{country}_selected.csv", index=False)
        pd.DataFrame(diag, columns=["country", "formation_start", "n_eligible", "n_components", "k",
                                    "silhouette", "chance_same_cluster"]).to_csv(parts / f"{country}_clusters.csv", index=False)
        pd.DataFrame(rec, columns=["country", "formation_start", "ticker_a", "ticker_b", "same_cluster",
                                   "in_pca_top", "in_ggr_top"]).to_csv(parts / f"{country}_recovery.csv", index=False)
    summarise(cfg, res, parts)


def summarise(cfg, res, parts):
    countries = cfg["data"]["countries"]
    if not all((parts / f"{c}_daily.csv").exists() for c in countries):
        print("Not all countries are finished yet: run the command again to finish.")
        return
    rd = lambda n: pd.concat([pd.read_csv(parts / f"{c}_{n}.csv") for c in countries], ignore_index=True)
    rec, sel, clu = rd("recovery"), rd("selected"), rd("clusters")
    rec["pair"] = [" / ".join(sorted(x)) for x in zip(rec.ticker_a, rec.ticker_b)]   # same label whatever the column order
    rec = rec.merge(clu[["country", "formation_start", "chance_same_cluster"]], on=["country", "formation_start"])
    table = rec.groupby(["country", "pair"]).agg(windows_both_eligible=("same_cluster", "size"),
                                                 same_cluster=("same_cluster", "mean"),
                                                 chance_same_cluster=("chance_same_cluster", "mean"),
                                                 selected_pca_kmeans=("in_pca_top", "mean"),
                                                 selected_ggr=("in_ggr_top", "mean")).reset_index()
    table.to_csv(res / "pca_recovery_by_pair.csv", index=False)
    sel.to_csv(res / "pca_selected_pairs.csv", index=False)   # all selected pairs, both methods, used by step 5
    comp = sel.groupby(["country", "method", "kind"]).size().unstack(fill_value=0)
    comp.to_csv(res / "pca_selected_composition.csv")
    prob = sel[sel.kind == "probable_dual_class"].groupby(["country", "ticker_a", "ticker_b"]).size()
    prob.rename("windows_selected").reset_index().to_csv(res / "probable_dual_class_candidates.csv", index=False)
    clu.to_csv(res / "pca_clusters_by_window.csv", index=False)
    daily = pd.concat({c: pd.read_csv(parts / f"{c}_daily.csv", index_col=0, parse_dates=True)["ret"] for c in countries}, axis=1)
    daily["pooled_equal_weight"] = daily[countries].mean(axis=1)
    daily.to_csv(res / "pca_daily_returns_gross.csv")
    pd.concat([pd.read_csv(parts / f"{c}_trades.csv") for c in countries]).to_csv(res / "pca_trades.csv", index=False)
    dev_end, test_start = pd.Timestamp(cfg["split"]["development_end"]), pd.Timestamp(cfg["split"]["test_start"])
    rows = []
    for name in daily.columns:
        r = daily[name]
        for label, part in (("all", r), ("development", r[r.index <= dev_end]), ("test", r[r.index >= test_start])):
            d = stats(part, name)
            d["period"] = label
            rows.append(d)
    summ = pd.DataFrame(rows)[["series", "period", "n_days", "ann_mean", "ann_vol", "sharpe", "t_stat_mean"]]
    summ.to_csv(res / "pca_summary_gross.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nPCA+k-means, gross:\n", summ.round(3).to_string(index=False))
    print("\nRecovery of the 19 verified pairs (share of windows where both are eligible):\n",
          table.round(2).to_string(index=False))
    print("\nWhat was selected (counts of pair-windows):\n", comp.to_string())
    print("\nClusters: mean components", round(clu.n_components.mean(), 1), "| mean k", round(clu.k.mean(), 1),
          "| mean silhouette", round(clu.silhouette.mean(), 3))


if __name__ == "__main__":
    main()
