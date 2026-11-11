"""Step 1: build the clean data from the frozen raw files. Raw files are never modified.

Run from the project root:  python -m src.clean_data
Output in data/clean/: returns_adj, close, adj_close, volume, flags_large_moves, clean_manifest.
"""
import glob
import hashlib
import json

import pandas as pd

from src.utils import ROOT, apply_no_trading_days, apply_price_corrections, load_config


def latest(prefix, raw_dir):
    path = sorted(glob.glob(str(raw_dir / f"{prefix}_*.csv")))[-1]
    return pd.read_csv(path, index_col=0, parse_dates=True), path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def returns_on_own_days(prices):
    """Return of each ticker between its own consecutive trading days.

    The calendar is the union of four markets, so a ticker has empty cells on other markets' holidays.
    Computing the return on the ticker's own days keeps the return that spans a holiday.
    """
    out = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)
    for t in prices.columns:
        out[t] = prices[t].dropna().pct_change()
    return out


def main():
    cfg = load_config()
    raw = ROOT / cfg["data"]["raw_dir"]
    clean = ROOT / cfg["data"]["clean_dir"]
    clean.mkdir(parents=True, exist_ok=True)
    c = cfg["cleaning"]

    close, f_close = latest("close", raw)
    adj, f_adj = latest("adj_close", raw)
    volume, f_vol = latest("volume", raw)

    # 1. GOOG (class C) did not exist before its start date: Yahoo back-fills a near-constant series.
    mask = close.index < pd.Timestamp(c["alphabet_class_c_start"])
    n_masked = int(close.loc[mask, "GOOG"].notna().sum())
    for df in (close, adj, volume):
        df.loc[mask, "GOOG"] = float("nan")

    # 1b. Single wrong Yahoo prices confirmed by two independent sources (config: cleaning.price_corrections)
    n_fixed = apply_price_corrections(close, adj, cfg)
    print(f"Prices corrected from independent sources: {n_fixed}")
    print(f"Days without trading masked: {apply_no_trading_days(close, adj, volume, cfg)}")

    # 2. Volume of market indices is not meaningful
    if not c["volume_for_indices"]:
        volume = volume.drop(columns=[t for t in volume.columns if t.startswith("^")])

    # 3. Point-in-time total returns from adjusted close
    ret = returns_on_own_days(adj)

    # 4. Flag (do not change) very large daily moves, for manual check against a second source
    stacked = ret.stack()
    flags = stacked[stacked.abs() > c["review_flag_abs_return"]].rename("return").reset_index()
    flags.columns = ["date", "ticker", "return"]
    flags = flags.sort_values(["ticker", "date"])

    files = {"returns_adj": ret, "close": close, "adj_close": adj, "volume": volume}
    manifest = {"source_files": {"close": f_close.split("/")[-1], "adj_close": f_adj.split("/")[-1],
                                 "volume": f_vol.split("/")[-1]},
                "goog_masked_days": n_masked, "output": {}}
    for name, df in files.items():
        df.index.name = "date"
        p = clean / f"{name}.csv"
        df.to_csv(p)
        manifest["output"][name] = {"rows": int(len(df)), "columns": int(df.shape[1]), "sha256": sha256(p)}
    flags.to_csv(clean / "flags_large_moves.csv", index=False)
    with open(clean / "clean_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"GOOG masked before {c['alphabet_class_c_start']}: {n_masked} days")
    print("Volume columns kept:", volume.shape[1], "(indices dropped)")
    print("Return days per ticker (min, max):", int(ret.notna().sum().min()), int(ret.notna().sum().max()))
    print(f"\nDays with |return| > {c['review_flag_abs_return']:.0%}, kept as they are, to verify:")
    print(flags.assign(**{"return": flags["return"].round(3)}).to_string(index=False))


if __name__ == "__main__":
    main()
