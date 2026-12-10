"""Step 2c: per-country calendars and clean returns for the whole universe.

Run from the project root:  python -m src.build_universe
Reads the frozen universe download (data/universe), writes to data/clean (not committed)
and a small summary to results/.
Rules (config.yaml, cleaning.calendar_alignment):
 - Alphabet class C (GOOG) before its first trading day is masked (same rule as step 1).
 - Country calendar = dates on which at least `min_active_share` of that country's
   listed tickers have a price. A ticker counts as listed between its first and last price date.
 - No filling of gaps. Returns are computed on each ticker's own trading days (point in time).
"""
import glob
import json

import pandas as pd

from src.utils import ROOT, apply_no_trading_days, apply_price_corrections, load_config


def latest(folder, pattern):
    files = sorted(folder.glob(pattern))
    if not files:
        raise SystemExit(f"No file matching {pattern} in {folder}")
    return files[-1]


def country_calendar(prices, min_active_share):
    """Dates on which at least min_active_share of the listed tickers have a price."""
    has_price = prices.notna()
    first = has_price.idxmax()
    last = has_price[::-1].idxmax()
    idx = prices.index.to_numpy()[:, None]
    listed = (idx >= first.to_numpy()[None, :]) & (idx <= last.to_numpy()[None, :])
    share = has_price.to_numpy().sum(axis=1) / listed.sum(axis=1).clip(min=1)
    return prices.index[share >= min_active_share]


def returns_on_own_days(prices):
    """Per-ticker simple returns between its own consecutive trading days."""
    return pd.concat({c: prices[c].dropna().pct_change() for c in prices.columns}, axis=1).reindex(prices.index)


def main(share=None, out_dir=None, write_summary=True):
    """share / out_dir override the config (used by the calendar sensitivity of step 7); the defaults rebuild the main data."""
    cfg = load_config()
    cal = cfg["cleaning"]["calendar_alignment"]
    share = cal["min_active_share"] if share is None else share
    folder = ROOT / cfg["universe"]["universe_dir"]
    out = out_dir or ROOT / cfg["data"]["clean_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    meta = pd.read_csv(folder / "universe_size_filtered.csv")
    ex = cfg["universe"]["name_exclude"]
    name = meta["longName"].fillna(meta["shortName"]).fillna("")
    drop = name.str.contains(ex["name_regex"], case=False, regex=True) | meta["symbol"].str.contains(ex["symbol_regex"], regex=True)
    pair_tickers = set(pd.read_csv(ROOT / cfg["data"]["pairs_file"])[["ticker_A", "ticker_B"]].to_numpy().ravel())
    clash = sorted(set(meta.loc[drop, "symbol"]) & pair_tickers)
    if clash:
        raise SystemExit(f"Name rule would exclude dual-class pair tickers: {clash}")
    if write_summary:
        meta.loc[drop, ["symbol", "country", "longName"]].to_csv(ROOT / ex["excluded_list_file"], index=False)
    print(f"Excluded by name rule: {int(drop.sum())} -> {meta.loc[drop].groupby('country').size().to_dict()}")
    # Swiss second trading lines (buyback lines, only the company buys): same share as the main line, not investable
    second = meta["shortName"].fillna("").str.contains(ex["second_line_regex"], case=False, regex=True) & ~drop
    if set(meta.loc[second, "symbol"]) & pair_tickers:
        raise SystemExit(f"Second-line rule would exclude dual-class pair tickers: {sorted(set(meta.loc[second, 'symbol']) & pair_tickers)}")
    if write_summary:
        meta.loc[second, ["symbol", "country", "shortName", "longName"]].to_csv(ROOT / ex["second_line_list_file"], index=False)
    print(f"Excluded as second trading lines: {int(second.sum())}")
    meta = meta.loc[~drop & ~second]
    country_of = dict(zip(meta.symbol, meta.country))
    close = pd.read_csv(latest(folder, "universe_close_*.csv.gz"), index_col=0, parse_dates=True)
    adj = pd.read_csv(latest(folder, "universe_adj_close_*.csv.gz"), index_col=0, parse_dates=True)
    vol = pd.read_csv(latest(folder, "universe_volume_*.csv.gz"), index_col=0, parse_dates=True)

    c_start = pd.Timestamp(cfg["cleaning"]["alphabet_class_c_start"])
    if "GOOG" in close.columns:
        for df in (close, adj, vol):
            df.loc[df.index < c_start, "GOOG"] = float("nan")
    # single wrong Yahoo prices confirmed by two independent sources (config: cleaning.price_corrections)
    print(f"Prices corrected from independent sources: {apply_price_corrections(close, adj, cfg)}")
    print(f"Days without trading masked: {apply_no_trading_days(close, adj, vol, cfg)}")
    # Remove invalid adjusted prices
    invalid = adj <= 0
    print("Invalid adjusted prices:", invalid.sum().sum())

    adj = adj.mask(invalid)
    close = close.mask(invalid)
    vol = vol.mask(invalid)
    rows, manifest = [], {}
    for country in cfg["data"]["countries"]:
        cols = [c for c in adj.columns if country_of.get(c) == country]
        dates = country_calendar(adj[cols], share)
        a, c_, v = adj.loc[dates, cols], close.loc[dates, cols], vol.loc[dates, cols]
        ret = returns_on_own_days(a)
                # Ignore returns across invalid price intervals
        bad = invalid.loc[dates, cols]

        for c in cols:
            if bad[c].any():
                groups = bad[c].cumsum()
                ret[c] = a[c].dropna().groupby(groups).pct_change()
        for name, df in (("returns", ret), ("close", c_), ("volume", v)):
            df.to_csv(out / f"universe_{name}_{country}.csv.gz")
        big = int((ret.abs() > cfg["cleaning"]["review_flag_abs_return"]).to_numpy().sum())
        rows.append({"country": country, "n_tickers": len(cols), "n_dates_union": len(adj.index),
                     "n_dates_country_calendar": len(dates), "min_active_share": share,
                     "n_returns_over_flag": big})
        manifest[country] = {"tickers": len(cols), "dates": len(dates)}
    summary = pd.DataFrame(rows)
    if write_summary:
        summary.to_csv(ROOT / "results" / "universe_summary.csv", index=False)
    with open(out / "universe_clean_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"min_active_share": share, "countries": manifest}, f, indent=2)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
