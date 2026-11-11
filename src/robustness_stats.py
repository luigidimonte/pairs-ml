"""Step 7a: extra statistics on the step 6 backtests (no new simulation).

Run from the project root:  python -m src.robustness_stats
 1. Stationary bootstrap confidence intervals for the net Sharpe ratio and for its difference from GGR.
 2. Holm correction over all strategies with at least one test-period trade (two-sided Newey-West p-values).
 3. Sharpe ratio by calendar year.
 4. Gross and net profit by type of selected pair (verified dual-class, probable dual-class, other).
"""
import numpy as np
import pandas as pd
from scipy import stats as sps

from src.backtest import CACHE, pooled_series, stats_row
from src.utils import ROOT, load_config

KEY = ["ggr_uncapped", "pca_uncapped", "ml_xgboost_20_p50", "ml_xgboost_20_p60", "pca_dualclass"]


def net_series(name, cfg, cost):
    res = pd.read_pickle(CACHE / f"{name}.pkl")
    g, e = pooled_series(res["daily"], "test", cfg)
    return (g - cost / 1e4 * e).dropna()


def stationary_indices(T, n_boot, mean_block, rng):
    """Politis-Romano stationary bootstrap: blocks of geometric length, wrapped around the sample."""
    restart = rng.random((n_boot, T)) < 1.0 / mean_block
    restart[:, 0] = True
    starts = rng.integers(0, T, size=(n_boot, T))
    pos = np.arange(T)[None, :]
    block_start_pos = np.maximum.accumulate(np.where(restart, pos, 0), axis=1)
    return (np.take_along_axis(starts, block_start_pos, axis=1) + pos - block_start_pos) % T


def sharpe(x):
    return x.mean(axis=-1) / x.std(axis=-1, ddof=1) * np.sqrt(252)


def holm(pvals, alpha):
    order = np.argsort(pvals)
    m = len(pvals)
    reject = np.zeros(m, bool)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            break
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * np.asarray(pvals)[order]))
    out = np.empty(m)
    out[order] = adj
    return reject, out


def main():
    cfg = load_config()
    rb, bt = cfg["robustness"], cfg["backtest"]
    res_dir = ROOT / "results"
    rng = np.random.default_rng(cfg["project"]["seed"])

    # 1. bootstrap
    rows = []
    for cost in (0, bt["cost_anchor_bps"]):
        series = pd.concat({n: net_series(n, cfg, cost) for n in KEY}, axis=1).dropna()
        idx = stationary_indices(len(series), rb["bootstrap"]["n_boot"], rb["bootstrap"]["mean_block_days"], rng)
        sh = {n: sharpe(series[n].to_numpy()[idx]) for n in KEY}
        for n in KEY:
            lo, hi = np.percentile(sh[n], [2.5, 97.5])
            row = {"strategy": n, "cost_bps": cost, "sharpe": sharpe(series[n].to_numpy()), "ci_low": lo, "ci_high": hi}
            if n != "ggr_uncapped":
                d = sh[n] - sh["ggr_uncapped"]
                row.update(diff_vs_ggr=sharpe(series[n].to_numpy()) - sharpe(series["ggr_uncapped"].to_numpy()),
                           diff_ci_low=np.percentile(d, 2.5), diff_ci_high=np.percentile(d, 97.5))
            rows.append(row)
    boot = pd.DataFrame(rows)
    boot.to_csv(res_dir / "robustness_bootstrap.csv", index=False)

    # 2. Holm over all strategies with test trades
    names = [p.stem for p in sorted(CACHE.glob("*.pkl")) if p.stem != "pair_windows"]
    out = []
    for cost in (0, bt["cost_anchor_bps"]):
        tab = []
        for n in names:
            res = pd.read_pickle(CACHE / f"{n}.pkl")
            if not res["trades"].is_test.any():
                continue
            g, e = pooled_series(res["daily"], "test", cfg)
            r = stats_row(g, e, cost, bt["newey_west_lags"])
            tab.append({"strategy": n, "cost_bps": cost, "sharpe": r["sharpe"], "t_newey_west": r["t_newey_west"],
                        "p_value": 2 * (1 - sps.norm.cdf(abs(r["t_newey_west"])))})
        tab = pd.DataFrame(tab)
        tab["reject_holm"], tab["p_holm"] = holm(tab.p_value.to_numpy(), rb["significance_level"])
        tab["positive"] = tab.sharpe > 0
        out.append(tab)
    hl = pd.concat(out)
    hl.to_csv(res_dir / "robustness_holm.csv", index=False)

    # 3. by calendar year
    rows = []
    for n in KEY:
        for cost in (0, bt["cost_anchor_bps"]):
            s = net_series(n, cfg, cost)
            for y, grp in s.groupby(s.index.year):
                rows.append({"strategy": n, "cost_bps": cost, "year": y, "n_days": len(grp),
                             "ann_mean": grp.mean() * 252, "sharpe": grp.mean() / grp.std(ddof=1) * np.sqrt(252)})
    pd.DataFrame(rows).to_csv(res_dir / "robustness_by_year.csv", index=False)

    # 4. profit by type of selected pair
    sel = pd.read_csv(res_dir / "pca_selected_pairs.csv")
    sel["fstart"] = sel.formation_start.astype(str)
    kinds = sel.drop_duplicates(["method", "country", "fstart", "ticker_a", "ticker_b"])
    rows = []
    for n, method in (("ggr_uncapped", "ggr"), ("pca_uncapped", "pca_kmeans")):
        t = pd.read_pickle(CACHE / f"{n}.pkl")["trades"]
        t = t[t.is_test].merge(kinds[kinds.method == method][["country", "fstart", "ticker_a", "ticker_b", "kind"]],
                               left_on=["country", "fstart", "a", "b"], right_on=["country", "fstart", "ticker_a", "ticker_b"])
        for kind, g in t.groupby("kind"):
            rows.append({"strategy": n, "kind": kind, "n_trades": len(g), "share_of_trades": len(g) / len(t),
                         "mean_gross_bps": 1e4 * g.gross_pnl.mean(),
                         "mean_net58_bps": 1e4 * g.gross_pnl.mean() - bt["cost_anchor_bps"],
                         "share_of_gross_profit": g.gross_pnl.sum() / t.gross_pnl.sum()})
    kind_tab = pd.DataFrame(rows)
    kind_tab.to_csv(res_dir / "robustness_pnl_by_pair_kind.csv", index=False)

    pd.set_option("display.width", 220)
    print("BOOTSTRAP (95% CI, test period):\n", boot.round(2).to_string(index=False))
    for cost in (0, bt["cost_anchor_bps"]):
        h = hl[hl.cost_bps == cost]
        print(f"\nHOLM at {cost} bps: {len(h)} strategies, {int((h.reject_holm & h.positive).sum())} significantly positive, "
              f"{int((h.reject_holm & ~h.positive).sum())} significantly negative (5%, Holm)")
    print("\nBY YEAR (net 58 bps):\n", pd.read_csv(res_dir / "robustness_by_year.csv").query("cost_bps == 58")
          .pivot(index="strategy", columns="year", values="sharpe").round(2).to_string())
    print("\nPROFIT BY TYPE OF PAIR (test):\n", kind_tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
