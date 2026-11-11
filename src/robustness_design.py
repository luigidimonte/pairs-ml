"""Step 7c: sensitivity of two design choices. Main results are never overwritten.

Run from the project root:
    python -m src.robustness_design calendar 0.3     # build the country calendars with 30% active share (about 2.5 minutes)
    python -m src.robustness_design gatev 0.3 CH     # GGR benchmark on those data, one country at a time (resumable)
    python -m src.robustness_design calendar_summary # compare 30%, 50% (main) and 70%
    python -m src.robustness_design clusters         # cluster count with the extended grid, on a sample of windows
"""
import sys
import warnings

import numpy as np
import pandas as pd

from src import build_universe
from src.gatev import eligible_and_index, load_country, run_country, ssd_matrix, stats, top_pairs
from src.pca_kmeans import cluster_stocks
from src.utils import ROOT, load_config


def calendar_dir(share):
    return ROOT / "data" / f"clean_share{int(round(share * 100))}"


def pooled_test_gross(series, cfg):
    d = pd.concat(series, axis=1)
    pooled = d.mean(axis=1)
    return pooled[pooled.index >= pd.Timestamp(cfg["split"]["test_start"])]


def calendar_summary(cfg):
    rows = []
    for share in cfg["robustness"]["calendar_shares"]:
        if abs(share - cfg["cleaning"]["calendar_alignment"]["min_active_share"]) < 1e-9:
            old = pd.read_csv(ROOT / "results" / "gatev_daily_returns_gross_primary.csv", index_col=0, parse_dates=True)
            series = {c: old[c] for c in cfg["data"]["countries"]}
        else:
            folder = calendar_dir(share)
            series = {c: pd.read_pickle(folder / f"gatev_{c}.pkl") for c in cfg["data"]["countries"]
                      if (folder / f"gatev_{c}.pkl").exists()}
            if len(series) < len(cfg["data"]["countries"]):
                print(f"share {share}: not all countries done yet")
                continue
        dev_end = pd.Timestamp(cfg["split"]["development_end"])
        pooled = pd.concat(series, axis=1).mean(axis=1)
        for label, part in (("development", pooled[pooled.index <= dev_end]),
                            ("test", pooled[pooled.index >= pd.Timestamp(cfg["split"]["test_start"])])):
            r = stats(part, f"share_{share}")
            r.update(min_active_share=share, period=label)
            rows.append(r)
    out = pd.DataFrame(rows)[["min_active_share", "period", "n_days", "ann_mean", "ann_vol", "sharpe"]]
    out.to_csv(ROOT / "results" / "robustness_calendar.csv", index=False)
    print(out.round(3).to_string(index=False))


def clusters(cfg):
    p = dict(cfg["pca_kmeans"])
    p_ext = dict(p, n_clusters_grid=cfg["robustness"]["k_grid_extended"])
    pairs = pd.read_csv(ROOT / cfg["data"]["pairs_file"])
    b, ru = cfg["benchmark_gatev"], cfg["universe"]["returns_error_rule"]
    liq = cfg["universe"]["liquidity_filter"]["drop_bottom_fraction"]
    rows = []
    for country in cfg["data"]["countries"]:
        ret, close, vol = load_country(country, ROOT / cfg["data"]["clean_dir"])
        truth = [(r.ticker_A, r.ticker_B) for r in pairs[pairs.country == country].itertuples()]
        dates = ret.index
        start = pd.Timestamp(dates[0].year, dates[0].month, 1)
        start = start + pd.DateOffset(months=1) if start < dates[0] else start
        w = 0
        while start + pd.DateOffset(months=b["formation_months"] + b["trading_months"]) <= dates[-1] + pd.Timedelta(days=1):
            if w % cfg["robustness"]["k_sample_every_n_windows"] == 0:
                f = (dates >= start) & (dates < start + pd.DateOffset(months=b["formation_months"]))
                cols, idx = eligible_and_index(ret[f], close[f], vol[f], liq, ru["max_up"], ru["max_down"])
                if idx is not None:
                    ssd = ssd_matrix(idx)
                    pos = {c: i for i, c in enumerate(cols)}
                    for label, params in (("main_grid", p), ("extended_grid", p_ext)):
                        lab, n_comp, k, sil = cluster_stocks(ret[f], cols, params, cfg["project"]["seed"])
                        same = lab[:, None] == lab[None, :]
                        top = {frozenset(x[:2]) for x in top_pairs(ssd, cols, b["n_pairs"], mask=same)}
                        for a, c in truth:
                            if a in pos and c in pos:
                                rows.append({"country": country, "window": str(start.date()), "grid": label, "k": k,
                                             "silhouette": sil, "same_cluster": bool(same[pos[a], pos[c]]),
                                             "selected": frozenset((a, c)) in top,
                                             "chance": float(((np.bincount(lab) / len(lab)) ** 2).sum())})
            w += 1
            start += pd.DateOffset(months=1)
        print(f"{country} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "robustness_clusters_rows.csv", index=False)
    summ = df.groupby("grid").agg(windows=("window", "nunique"), pair_windows=("same_cluster", "size"), mean_k=("k", "mean"),
                                   mean_silhouette=("silhouette", "mean"), same_cluster=("same_cluster", "mean"),
                                   chance=("chance", "mean"), selected=("selected", "mean")).reset_index()
    summ.to_csv(ROOT / "results" / "robustness_clusters.csv", index=False)
    print(summ.round(3).to_string(index=False))
    print(df.groupby(["grid", "k"]).size().unstack(0).fillna(0).astype(int).to_string())


def main():
    warnings.filterwarnings("ignore")
    cfg = load_config()
    cmd = sys.argv[1]
    if cmd == "calendar":
        share = float(sys.argv[2])
        folder = calendar_dir(share)
        folder.mkdir(exist_ok=True)
        build_universe.main(share=share, out_dir=folder, write_summary=False)
    elif cmd == "gatev":
        share, country = float(sys.argv[2]), sys.argv[3]
        folder = calendar_dir(share)
        strat, _, _, _ = run_country(country, cfg, folder)
        pd.to_pickle(strat, folder / f"gatev_{country}.pkl")
        print(f"{country} done")
    elif cmd == "calendar_summary":
        calendar_summary(cfg)
    elif cmd == "clusters":
        clusters(cfg)


if __name__ == "__main__":
    main()
