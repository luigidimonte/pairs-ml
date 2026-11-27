"""Export the pooled daily return series of the headline strategies from the local backtest cache to results/.

The backtest cache (results/backtest_cache/*.pkl) is git-ignored, so the figure of cumulative net returns needs the
daily series as a saved output. Nothing is recomputed: the series is built with the unchanged functions of
src/backtest.py (pooled_series for the equal-weight pooling, the cost rule of stats_row), and the script checks that
its Sharpe ratios equal those of results/backtest_summary.csv before writing.

Run from the project root (after python -m src.backtest):  python -m src.export_daily_series
Output: results/backtest_daily_test.csv (one row per test day and strategy).
"""
import numpy as np
import pandas as pd

from src.backtest import CACHE, pooled_series, stats_row
from src.stages import HEADLINE
from src.utils import ROOT, load_config


def main():
    cfg = load_config()
    cost = cfg["backtest"]["cost_anchor_bps"]
    lags = cfg["backtest"]["newey_west_lags"]
    summary = pd.read_csv(ROOT / "results" / "backtest_summary.csv")
    frames = []
    for name in HEADLINE:
        res = pd.read_pickle(CACHE / f"{name}.pkl")
        g, e = pooled_series(res["daily"], "test", cfg)
        for c in (0, cost):                                   # same statistics as backtest.summarise
            mine = stats_row(g, e, c, lags)
            ref = summary.query("strategy == @name and period == 'test' and cost_bps == @c").iloc[0]
            for k in ("n_days", "ann_mean", "sharpe", "t_newey_west"):
                if not np.isclose(mine[k], ref[k], rtol=0, atol=1e-12):
                    raise SystemExit(f"{name} {c} bps {k}: {mine[k]} differs from backtest_summary.csv {ref[k]}")
        frames.append(pd.DataFrame({"date": g.index, "strategy": name, "gross_return": g.to_numpy(),
                                    "entries": e.to_numpy(), f"net_return_{cost}bps": (g - cost / 1e4 * e).to_numpy()}))
        print(f"{name}: {len(g)} days, Sharpe gross and net at {cost} bps equal to backtest_summary.csv")
    out = pd.concat(frames, ignore_index=True).dropna(subset=["gross_return"])
    out.to_csv(ROOT / "results" / "backtest_daily_test.csv", index=False)
    print(f"written results/backtest_daily_test.csv ({len(out)} rows)")


if __name__ == "__main__":
    main()
