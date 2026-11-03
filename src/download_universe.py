"""Step 2b: apply the size filter to the screened universe and download its prices.

Run from the project root:  python -m src.download_universe
Needs internet (run on your own computer). It can take a while; if it stops, run it again:
batches already downloaded are kept and skipped.
"""
import hashlib
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

from src.utils import ROOT, load_config

BATCH = 100


def latest_screen(folder):
    files = sorted(folder.glob("screen_2*.csv"))
    if not files:
        raise SystemExit("No screen_*.csv found: run python -m src.screen_universe first.")
    return files[-1]


def apply_size_filter(universe, fraction):
    """Within each country: keep tickers whose market cap is at least the `fraction` quantile.
    Tickers without a market cap are excluded."""
    kept = []
    for country, g in universe.groupby("country"):
        thr = g["marketCap"].dropna().quantile(fraction)
        kept.append(g[g["marketCap"] >= thr])
    return pd.concat(kept, ignore_index=True)


def download_batch(tickers, start, end):
    raw = yf.download(tickers, start=start, end=end, auto_adjust=False,
                      group_by="column", progress=False, threads=True)
    if raw is None or raw.empty:
        return None
    if not isinstance(raw.columns, pd.MultiIndex):  # single ticker safety
        raw.columns = pd.MultiIndex.from_product([raw.columns, tickers[:1]])
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    return raw[["Close", "Adj Close", "Volume"]]


def main():
    cfg = load_config()
    u = cfg["universe"]
    folder = ROOT / u["universe_dir"]
    batch_dir = folder / "batches"
    batch_dir.mkdir(parents=True, exist_ok=True)

    screen_path = latest_screen(folder)
    universe = pd.read_csv(screen_path)
    kept = apply_size_filter(universe, u["size_filter"]["drop_bottom_fraction"])
    kept.to_csv(folder / "universe_size_filtered.csv", index=False)
    print(f"Screen {screen_path.name}: {len(universe)} listed, {len(kept)} kept after size filter")
    print(kept.groupby("country").size().to_string())

    start = cfg["data"]["start_date"]
    end = (pd.Timestamp(cfg["data"]["end_date"]) + timedelta(days=1)).strftime("%Y-%m-%d")
    tickers = sorted(kept["symbol"].unique())
    n_batches = (len(tickers) + BATCH - 1) // BATCH

    for i in range(n_batches):
        path = batch_dir / f"batch_{i:03d}.pkl"
        if path.exists():
            continue
        chunk = tickers[i * BATCH:(i + 1) * BATCH]
        try:
            data = download_batch(chunk, start, end)
        except Exception as e:
            print(f"batch {i + 1}/{n_batches} failed ({e}); run again to retry")
            continue
        pd.to_pickle(data, path)
        print(f"batch {i + 1}/{n_batches} done")

    parts = [pd.read_pickle(p) for p in sorted(batch_dir.glob("batch_*.pkl"))]
    parts = [p for p in parts if p is not None]
    if len(parts) < n_batches:
        print(f"Only {len(parts)}/{n_batches} batches available: run the command again.")
        return
    full = pd.concat(parts, axis=1).sort_index()
    full = full.loc[:, ~full.columns.duplicated()]
    out = {"close": "Close", "adj_close": "Adj Close", "volume": "Volume"}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    files = {}
    for name, field in out.items():
        df = full[field].dropna(axis=1, how="all")
        p = folder / f"universe_{name}_{stamp}.csv.gz"
        df.to_csv(p)
        files[p.name] = {"shape": list(df.shape), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    no_data = sorted(set(tickers) - set(full["Close"].dropna(axis=1, how="all").columns))
    with open(folder / f"universe_manifest_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump({"snapshot_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "yfinance_version": yf.__version__, "screen_file": screen_path.name,
                   "n_requested": len(tickers), "n_without_any_data": len(no_data),
                   "tickers_without_data": no_data, "files": files}, f, indent=2)
    print(f"Done. {len(tickers) - len(no_data)} tickers with data, {len(no_data)} without any data.")


if __name__ == "__main__":
    main()
