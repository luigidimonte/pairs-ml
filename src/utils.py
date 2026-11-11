"""Shared helpers: project paths, config loading, reproducibility."""
import random
from pathlib import Path

import numpy as np
import yaml

import os

# Project root. PAIRS_ROOT lets the unchanged pipeline run in another folder with its own config.yaml, data/ and results/
# (used only for the confirmation on new countries, task E); by default it is the repository itself.
ROOT = Path(os.environ.get("PAIRS_ROOT", Path(__file__).resolve().parents[1])).resolve()


def load_config(path=None):
    """Load config.yaml (default: the one at the project root)."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    """Fix the random seeds used across the project."""
    random.seed(seed)
    np.random.seed(seed)


def apply_price_corrections(close, adj, cfg):
    """Replace single prices that Yahoo shows wrong and two independent sources confirm (config: cleaning.price_corrections).
    close := corrected value; adj_close := corrected value x Yahoo's own adjustment factor (adj_close / close) of that day,
    so dividends and splits stay adjusted as before. Volume is not changed. Works in place; returns the number of prices changed.
    If a source file is present locally, its sha256 must match the one recorded in the config."""
    import hashlib
    n = 0
    for fix in cfg["cleaning"].get("price_corrections", []):
        for src in fix["sources"]:
            path = ROOT / src["file"]
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != src["sha256"]:
                raise SystemExit(f"sha256 mismatch for {src['file']}")
        t, d = fix["ticker"], fix["date"]
        if t not in close.columns or d not in close.index.strftime("%Y-%m-%d"):
            continue
        day = close.index[close.index.strftime("%Y-%m-%d") == d][0]
        if abs(close.at[day, t] - fix["yahoo_close"]) > 1e-4:     # the error must still be the one that was verified
            raise SystemExit(f"{t} {d}: Yahoo close {close.at[day, t]} differs from the recorded {fix['yahoo_close']}")
        factor = adj.at[day, t] / close.at[day, t]
        close.at[day, t] = fix["value"]
        adj.at[day, t] = fix["value"] * factor
        n += 1
    return n


def apply_no_trading_days(close, adj, volume, cfg):
    """Days on which a stock did not trade but Yahoo shows invented prices (config: cleaning.no_trading_days):
    close, adjusted close and volume become missing. Nothing is filled in. Works in place; returns the number of days masked.
    The code stops if Yahoo's values are no longer the ones that were verified or a source file has a different sha256."""
    import hashlib
    n = 0
    for case in cfg["cleaning"].get("no_trading_days", []):
        for src in case["sources"]:
            if "file" in src:
                path = ROOT / src["file"]
                if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != src["sha256"]:
                    raise SystemExit(f"sha256 mismatch for {src['file']}")
        t = case["ticker"]
        if t not in close.columns:
            continue
        for d, expected in zip(case["dates"], case["yahoo_close"]):
            day = close.index[close.index.strftime("%Y-%m-%d") == d][0]
            if abs(close.at[day, t] - expected) > 1e-2:
                raise SystemExit(f"{t} {d}: Yahoo close {close.at[day, t]} differs from the recorded {expected}")
            for df in (close, adj, volume):
                if t in df.columns:
                    df.at[day, t] = float("nan")
            n += 1
    return n
