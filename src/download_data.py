"""Step 0: download the raw price data and freeze it with a manifest.

Run from the project root:  python -m src.download_data
Yahoo Finance must be reachable, so run it on your own computer.
Each download is saved with a manifest, so the exact data behind the results can be traced.
"""
import hashlib
import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

from src.utils import ROOT, load_config


def collect_tickers(pairs, indices):
    """All tickers of the pairs list, plus the market indices."""
    tickers = sorted(set(pairs["ticker_A"]) | set(pairs["ticker_B"]))
    return tickers + list(indices)


def sha256(path):
    """Fingerprint of a file, to detect any later change."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    cfg = load_config()
    d = cfg["data"]
    pairs = pd.read_csv(ROOT / d["pairs_file"])
    tickers = collect_tickers(pairs, d["indices"])

    # yfinance treats `end` as exclusive, so add one day to include end_date
    end = (date.fromisoformat(d["end_date"]) + timedelta(days=1)).isoformat()
    data = yf.download(tickers, start=d["start_date"], end=end,
                       auto_adjust=False, progress=False, group_by="column")

    out_dir = ROOT / d["raw_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")

    files = {}
    for field, name in [("Close", "close"), ("Adj Close", "adj_close"), ("Volume", "volume")]:
        df = data[field].copy()
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_localize(None)  # Excel and CSV round-trips need naive dates
        df.index.name = "date"
        path = out_dir / f"{name}_{stamp}.csv"
        df.to_csv(path)
        files[name] = {"file": path.name, "rows": int(len(df)), "sha256": sha256(path)}

    close = data["Close"]
    failed = [t for t in tickers if t not in close.columns or close[t].notna().sum() == 0]
    manifest = {
        "download_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "yfinance_version": yf.__version__,
        "pandas_version": pd.__version__,
        "start_date": d["start_date"],
        "end_date": d["end_date"],
        "n_tickers": len(tickers),
        "tickers": tickers,
        "failed_tickers": failed,
        "first_date": str(close.index.min().date()),
        "last_date": str(close.index.max().date()),
        "files": files,
    }
    with open(out_dir / f"manifest_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Downloaded {len(tickers)} tickers, {len(close)} rows, "
          f"{manifest['first_date']} to {manifest['last_date']}")
    print("Tickers with no data:", failed or "none")


if __name__ == "__main__":
    main()
