"""Step 2a: list the equities listed on each country's main exchange (Yahoo Finance screener).

Run from the project root:  python -m src.screen_universe
Needs internet, so run it on your own computer. The result is a dated snapshot of CURRENT listings.
"""
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf
from yfinance import EquityQuery

from src.utils import ROOT, load_config

PAGE = 250       # maximum page size of the screener
MAX_PAGES = 60   # safety stop
KEEP = ["symbol", "shortName", "longName", "exchange", "fullExchangeName", "currency",
        "marketCap", "regularMarketPrice", "averageDailyVolume3Month", "quoteType"]


def valid_exchanges(region):
    """Exchange codes accepted by the screener for a region, read from yfinance itself."""
    try:
        from yfinance.const import EQUITY_SCREENER_EQ_MAP
        return sorted(EQUITY_SCREENER_EQ_MAP["exchange"][region])
    except Exception:
        return None


def screen_exchange(region, exchange):
    """All equities of one exchange, largest market cap first, page by page."""
    query = EquityQuery("and", [EquityQuery("eq", ["region", region]),
                                EquityQuery("eq", ["exchange", exchange])])
    rows = []
    for page in range(MAX_PAGES):
        res = yf.screen(query, offset=page * PAGE, size=PAGE,
                        sortField="intradaymarketcap", sortAsc=False)
        quotes = res.get("quotes", [])
        rows += quotes
        if not quotes or len(rows) >= res.get("total", 0):
            break
    return rows


def coverage(universe, pairs):
    """For each dual-class pair: are both tickers in the screened universe of its country?"""
    rows = []
    for _, p in pairs.iterrows():
        have = set(universe.loc[universe.country == p.country, "symbol"])
        rows.append({"company": p.company, "country": p.country,
                     "ticker_A_in": p.ticker_A in have, "ticker_B_in": p.ticker_B in have})
    return pd.DataFrame(rows)


def size_preview(universe, pairs, fraction):
    """What the 'drop the bottom size decile' rule would keep, per country, and which pair tickers it would drop."""
    rows = []
    for country, g in universe.groupby("country"):
        mc = g["marketCap"].dropna()
        thr = mc.quantile(fraction) if len(mc) else float("nan")
        pair_tickers = set(pairs.loc[pairs.country == country, ["ticker_A", "ticker_B"]].values.ravel())
        dropped = sorted(g.loc[g.symbol.isin(pair_tickers) & (g.marketCap < thr), "symbol"])
        rows.append({"country": country, "n_listed": len(g), "n_no_market_cap": int(g.marketCap.isna().sum()),
                     "n_kept": int((g.marketCap >= thr).sum()), "pair_tickers_dropped": dropped})
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    u = cfg["universe"]
    out_dir = ROOT / u["universe_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for country, spec in u["screen"].items():
        ok = valid_exchanges(spec["region"])
        for ex in spec["exchanges"]:
            if ok is not None and ex not in ok:
                print(f"{country}: exchange code {ex} not accepted. Valid codes: {ok}")
                continue
            df = pd.DataFrame(screen_exchange(spec["region"], ex))
            df = df[[c for c in KEEP if c in df.columns]].copy()
            df["country"] = country
            frames.append(df)
            print(f"{country} {ex}: {len(df)} equities")
    universe = pd.concat(frames, ignore_index=True).drop_duplicates("symbol")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    path = out_dir / f"screen_{stamp}.csv"
    universe.to_csv(path, index=False)
    manifest = {"snapshot_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "yfinance_version": yf.__version__,
                "counts": universe.groupby("country").size().to_dict(),
                "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    with open(out_dir / f"screen_manifest_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    pairs = pd.read_csv(ROOT / cfg["data"]["pairs_file"])
    pd.set_option("display.width", 200)
    print("\nDual-class pairs found in the screened universe:")
    print(coverage(universe, pairs).to_string(index=False))
    print("\nPreview of the size filter (bottom fraction dropped by market cap, within country):")
    print(size_preview(universe, pairs, u["size_filter"]["drop_bottom_fraction"]).to_string(index=False))


if __name__ == "__main__":
    main()
