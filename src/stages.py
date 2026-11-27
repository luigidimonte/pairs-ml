"""Helpers shared by the four stage notebooks in notebooks/ (get data, clean, model, figures and tables).

The notebooks contain no analysis code: they run the modules of src/ in the order of README.md, or, by default,
check and display the saved outputs. Nothing here changes data or results.
"""
import hashlib
import json
import subprocess
import sys

import pandas as pd

from src.utils import ROOT

# Commands of each stage, in the order of README.md ("How to run").
STAGES = {
    "get_data": [["download_data"], ["screen_universe"], ["download_universe"]],
    "clean": [["audit_data"], ["clean_data"], ["build_universe"], ["scan_reversals"]],
    "model": [["gatev"], ["pca_kmeans"], ["recovery_extended"], ["ml_dataset"], ["ml_models"],
              ["ml_predict_test"], ["backtest"], ["ml_walkforward_test"], ["backtest"], ["export_daily_series"],
              ["robustness_stats"],
              ["robustness_design", "clusters"], ["robustness_design", "calendar", "0.3"],
              ["robustness_design", "calendar", "0.7"]]
             + [["robustness_design", "gatev", s, c] for s in ("0.3", "0.7") for c in ("CH", "DE", "SE", "US")]
             + [["robustness_design", "calendar_summary"], ["verify_environment"]],
}

# Headline strategies of README.md and docs/REPORT.md (labels as in the report).
HEADLINE = {
    "ggr_uncapped": "GGR distance",
    "pca_uncapped": "PCA + k-means pairs",
    "ml_xgboost_20_p50": "PCA + k-means + ML filter (pre-specified: XGBoost, 20 days, 50%)",
    "pca_dualclass": "Same-company pairs only (exploratory, not pre-specified)",
}


def run(module, *args):
    """Run `python -m src.<module> <args>` from the project root; stop on the first error."""
    cmd = [sys.executable, "-m", f"src.{module}", *args]
    print("$", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def run_stage(name):
    for command in STAGES[name]:
        run(*command)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_manifest(manifest, folder=None):
    """Compare the sha256 recorded in a download or clean manifest with the local files.
    Returns one row per file: present or not, and whether the hash matches."""
    manifest = ROOT / manifest
    folder = ROOT / folder if folder else manifest.parent
    m = json.loads(manifest.read_text(encoding="utf-8"))
    entries = m.get("files") or m.get("output") or {}
    if not entries and "file" in m:  # screener manifest: one file at the top level
        entries = {m["file"]: {"file": m["file"], "sha256": m["sha256"]}}
    rows = []
    for key, info in entries.items():
        name = info.get("file", key)
        candidates = [folder / name] if "file" in info or "." in name else sorted(folder.glob(f"{name}.csv*"))
        path = candidates[0] if candidates else folder / name
        present = path.exists()
        rows.append({"manifest": manifest.name, "file": path.name, "present": present,
                     "sha256_matches": (sha256(path) == info["sha256"]) if present else None})
    return pd.DataFrame(rows)


def headline_table(cost_bps=58):
    """Main results table of README.md, read from results/backtest_summary.csv (test period, pooled)."""
    s = pd.read_csv(ROOT / "results" / "backtest_summary.csv")
    s = s[(s.period == "test") & s.strategy.isin(HEADLINE)]
    gross = s[s.cost_bps == 0].set_index("strategy")
    net = s[s.cost_bps == cost_bps].set_index("strategy")
    out = pd.DataFrame({
        "Strategy": [HEADLINE[k] for k in HEADLINE],
        "Sharpe gross": gross.loc[list(HEADLINE), "sharpe"].round(2).to_numpy(),
        f"Sharpe net at {cost_bps} bps": net.loc[list(HEADLINE), "sharpe"].round(2).to_numpy(),
        "Break-even cost (bps)": gross.loc[list(HEADLINE), "break_even_bps"].round(0).astype(int).to_numpy(),
    })
    return out
