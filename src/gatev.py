"""Step 3: Gatev, Goetzmann and Rouwenhorst (2006) distance benchmark, run inside each country.

Run from the project root:  python -m src.gatev
Everything is GROSS of transaction costs (costs are added in step 6).
For each country and each monthly start date:
  formation (12 months): tickers with a price on every day, minus the least liquid decile
    (median dollar volume in the window); normalised total-return index starting at 1;
    pairs ranked by sum of squared differences; best 20 kept.
  trading (next 6 months): open when the spread exceeds 2 formation std, one day later;
    close when the spread crosses zero; open pairs closed on the last day.
"""
import numpy as np
import pandas as pd

from src.utils import ROOT, load_config

TRADING_DAYS = 252


def load_country(country, folder):
    ret = pd.read_csv(folder / f"universe_returns_{country}.csv.gz", index_col=0, parse_dates=True)
    ret = ret.replace([np.inf, -np.inf], np.nan)
    close = pd.read_csv(folder / f"universe_close_{country}.csv.gz", index_col=0, parse_dates=True)
    vol = pd.read_csv(folder / f"universe_volume_{country}.csv.gz", index_col=0, parse_dates=True)
    return ret, close, vol


def eligible_and_index(ret_f, close_f, vol_f, liquidity_cut, max_up, max_down):
    """Tickers allowed into a formation window and their normalised total-return index (starts at 1).
    Rules: a price on every day, no daily return error (above max_up or below max_down),
    median dollar volume above the least liquid fraction `liquidity_cut`."""
    complete = close_f.notna().all(axis=0) & ~((ret_f > max_up) | (ret_f < max_down)).any(axis=0)
    cols = complete.index[complete]
    dollar = (close_f[cols] * vol_f[cols]).median(axis=0)
    cols = dollar.index[dollar > dollar.quantile(liquidity_cut)]
    if len(cols) < 2:
        return cols, None
    r = ret_f[cols].iloc[1:].fillna(0.0)
    idx = pd.concat([pd.DataFrame(1.0, index=[ret_f.index[0]], columns=cols), (1 + r).cumprod()])
    return cols, idx


def ssd_matrix(idx):
    x = idx.to_numpy()
    sq = (x ** 2).sum(axis=0)
    return sq[:, None] + sq[None, :] - 2 * x.T @ x


def top_pairs(ssd, cols, n_pairs, mask=None):
    """Best n_pairs (smallest SSD) among i<j; `mask` (bool matrix) restricts the allowed pairs."""
    iu = np.triu_indices(len(cols), k=1)
    vals = ssd[iu]
    if mask is not None:
        vals = np.where(mask[iu], vals, np.inf)
    k = min(n_pairs, int(np.isfinite(vals).sum()))
    if k == 0:
        return []
    top = np.argpartition(vals, k - 1)[:k]
    top = top[np.argsort(vals[top])]
    return [(cols[iu[0][i]], cols[iu[1][i]], float(vals[i])) for i in top]


def select_pairs(ret_f, close_f, vol_f, n_pairs, liquidity_cut, max_up, max_down):
    """Return list of (ticker_a, ticker_b, ssd) and the normalised index of the eligible tickers."""
    cols, idx = eligible_and_index(ret_f, close_f, vol_f, liquidity_cut, max_up, max_down)
    if idx is None:
        return [], None
    return top_pairs(ssd_matrix(idx), cols, n_pairs), idx


def trade_pair(d, ia, ib, sigma, thr, still_diverged):
    """Simulate one pair over the trading window. d = spread, ia/ib = normalised indices (arrays).
    Returns daily P&L increments (per 1 unit of long and 1 unit of short) and a list of trades."""
    n = len(d)
    inc = np.zeros(n)
    trades = []
    t = 0
    while t < n - 1:
        if abs(d[t]) > thr * sigma:
            s = np.sign(d[t])
            e = t + 1
            if still_diverged and d[e] * s <= 0:
                t += 1
                continue
            pos = -s                      # spread > 0 means A is rich: short A, long B
            u = e + 1
            exit_reason = "end"
            while u < n:
                if d[u] * s <= 0:
                    exit_reason = "convergence"
                    break
                u += 1
            u = min(u, n - 1)
            c_prev = 0.0
            for v in range(e + 1, u + 1):
                c = pos * ((ia[v] / ia[e] - 1) - (ib[v] / ib[e] - 1))
                inc[v] += c - c_prev
                c_prev = c
            trades.append((e, u, u - e, c_prev, exit_reason))
            t = u + 1
        else:
            t += 1
    return inc, trades


def run_country(country, cfg, folder):
    b = cfg["benchmark_gatev"]
    ret, close, vol = load_country(country, folder)
    dates = ret.index
    first, last = dates[0], dates[-1]
    liq_cut = cfg["universe"]["liquidity_filter"]["drop_bottom_fraction"]
    ru = cfg["universe"]["returns_error_rule"]
    daily, daily_strict, trades_all, pairs_all = {}, {}, [], []
    start = pd.Timestamp(first.year, first.month, 1)
    if start < first:
        start += pd.DateOffset(months=1)
    while True:
        f_end = start + pd.DateOffset(months=b["formation_months"])
        t_end = f_end + pd.DateOffset(months=b["trading_months"])
        if t_end > last + pd.Timedelta(days=1):
            break
        f_mask = (dates >= start) & (dates < f_end)
        t_mask = (dates >= f_end) & (dates < t_end)
        if f_mask.sum() < 200 or t_mask.sum() < 100:
            start += pd.DateOffset(months=1)
            continue
        pairs, idx = select_pairs(ret[f_mask], close[f_mask], vol[f_mask], b["n_pairs"], liq_cut, ru["max_up"], ru["max_down"])
        if pairs:
            tr = ret.loc[t_mask]
            f_last_idx = idx.iloc[-1]
            tdates = tr.index
            port = np.zeros(len(tdates))
            port_strict = np.zeros(len(tdates))
            for rank, (a, c, ssd) in enumerate(pairs, 1):
                f_a, f_b = idx[a].to_numpy(), idx[c].to_numpy()
                sigma = float(np.std(f_a - f_b, ddof=1))
                ia = f_last_idx[a] * (1 + tr[a].fillna(0.0)).cumprod().to_numpy()
                ib = f_last_idx[c] * (1 + tr[c].fillna(0.0)).cumprod().to_numpy()
                inc, trs = trade_pair(ia - ib, ia, ib, sigma, b["entry_threshold_std"],
                                      b["require_still_diverged"])
                breach = bool(((tr[[a, c]] > ru["max_up"]) | (tr[[a, c]] < ru["max_down"])).any().any())
                port += inc
                if not breach:
                    port_strict += inc
                pairs_all.append((country, start.date(), rank, a, c, ssd, sigma))
                for e, u, days, pnl, why in trs:
                    trades_all.append((country, start.date(), rank, a, c, tdates[e].date(),
                                       tdates[u].date(), days, pnl, why, breach))
            daily[start] = pd.Series(port / len(pairs), index=tdates)
            daily_strict[start] = pd.Series(port_strict / len(pairs), index=tdates)
        start += pd.DateOffset(months=1)
    strat = pd.concat(daily.values(), axis=1).mean(axis=1)   # mean over the overlapping portfolios active each day
    strat_strict = pd.concat(daily_strict.values(), axis=1).mean(axis=1)
    return strat, strat_strict, trades_all, pairs_all


def stats(r, name):
    r = r.dropna()
    if len(r) < 2:
        return {"series": name, "n_days": len(r)}
    m, s = r.mean(), r.std(ddof=1)
    return {"series": name, "n_days": len(r), "ann_mean": m * TRADING_DAYS, "ann_vol": s * np.sqrt(TRADING_DAYS),
            "sharpe": m / s * np.sqrt(TRADING_DAYS), "t_stat_mean": m / s * np.sqrt(len(r))}


def main():
    cfg = load_config()
    folder = ROOT / cfg["data"]["clean_dir"]
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    countries = cfg["data"]["countries"]
    series, series_strict, trades, pairs = {}, {}, [], []
    for country in countries:
        s, s_strict, tr, pr = run_country(country, cfg, folder)
        series[country], series_strict[country] = s, s_strict
        trades += tr
        pairs += pr
        print(f"{country}: {len(pr)} selected pairs, {len(tr)} trades")
    variants = {"primary": pd.DataFrame(series), "strict": pd.DataFrame(series_strict)}
    for name, d in variants.items():
        d["pooled_equal_weight"] = d[countries].mean(axis=1)
        d.to_csv(res / f"gatev_daily_returns_gross_{name}.csv")
    cols = ["country", "formation_start", "rank", "ticker_a", "ticker_b", "ssd", "formation_spread_std"]
    pd.DataFrame(pairs, columns=cols).to_csv(res / "gatev_pairs.csv", index=False)
    tcols = ["country", "formation_start", "rank", "ticker_a", "ticker_b", "entry", "exit", "days",
             "gross_pnl", "exit_reason", "return_error_in_trading_window"]
    tdf = pd.DataFrame(trades, columns=tcols)
    tdf.to_csv(res / "gatev_trades.csv", index=False)

    dev_end, test_start = pd.Timestamp(cfg["split"]["development_end"]), pd.Timestamp(cfg["split"]["test_start"])
    rows = []
    for variant, daily in variants.items():
        for name in daily.columns:
            r = daily[name]
            for label, part in (("all", r), ("development", r[r.index <= dev_end]), ("test", r[r.index >= test_start])):
                d = stats(part, name)
                d.update(variant=variant, series=name, period=label)
                rows.append(d)
    summary = pd.DataFrame(rows)[["variant", "series", "period", "n_days", "ann_mean", "ann_vol", "sharpe", "t_stat_mean"]]
    summary.to_csv(res / "gatev_summary_gross.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    print("\nTrades per country:", tdf.groupby("country").size().to_dict(),
          "| mean holding days:", round(tdf.days.mean(), 1),
          "| share closed by convergence:", round((tdf.exit_reason == "convergence").mean(), 3),
          "| trades with a return error in the trading window:", int(tdf.return_error_in_trading_window.sum()))


if __name__ == "__main__":
    main()
