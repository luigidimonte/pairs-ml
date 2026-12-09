import hashlib
import json
import subprocess
import sys

import pandas as pd

from src.utils import ROOT


# Execution order (reorganised with ChatGPT)
STAGES = {
    "get_data": [
        ["download_data"],
        ["screen_universe"],
        ["download_universe"]
    ],

    "clean": [
        ["audit_data"],
        ["clean_data"],
        ["build_universe"],
        ["scan_reversals"]
    ],

    "model": [
        ["gatev"],
        ["pca_kmeans"],
        ["recovery_extended"],
        ["ml_dataset"],
        ["ml_predict_test"],
        ["backtest"],
        ["ml_walkforward_test"],
        ["backtest"],
        ["export_daily_series"]
    ],

    "robustness": [
        ["robustness_stats"],
        ["robustness_design", "clusters"],
        ["robustness_design", "calendar", "0.3"],
        ["robustness_design", "calendar", "0.7"]
    ]
}


for s in ["0.3", "0.7"]:
    for country in ["CH", "DE", "SE", "US"]:
        STAGES["robustness"].append(
            ["robustness_design", "gatev", s, country]
        )

STAGES["robustness"].append(
    ["robustness_design", "calendar_summary"]
)


HEADLINE = {
    "ggr_uncapped": "GGR distance",
    "pca_uncapped": "PCA + k-means pairs",
    "ml_xgboost_20_p50": "PCA + k-means + ML filter",
    "pca_dualclass": "Same-company pairs only"
}


def run(module, *args):
    cmd = [sys.executable, "-m", f"src.{module}", *args]
    print("$", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def run_stage(name):
    for command in STAGES[name]:
        run(*command)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Check whether the original data have changed
def check_manifest(manifest, folder=None):

    manifest = ROOT / manifest

    if folder:
        folder = ROOT / folder
    else:
        folder = manifest.parent

    m = json.loads(manifest.read_text(encoding="utf-8"))
    entries = m.get("files") or m.get("output") or {}

    if not entries and "file" in m:
        entries = {
            m["file"]: {
                "file": m["file"],
                "sha256": m["sha256"]
            }
        }

    rows = []

    for key, info in entries.items():
        name = info.get("file", key)

        if "file" in info or "." in name:
            path = folder / name
        else:
            candidates = sorted(folder.glob(f"{name}.csv*"))
            path = candidates[0] if candidates else folder / name

        present = path.exists()

        matches = None
        if present:
            matches = sha256(path) == info["sha256"]

        rows.append({
            "manifest": manifest.name,
            "file": path.name,
            "present": present,
            "sha256_matches": matches
        })

    return pd.DataFrame(rows)


# Main results
def headline_table(cost_bps=58):

    s = pd.read_csv(ROOT / "results" / "backtest_summary.csv")

    s = s[
        (s.period == "test") &
        s.strategy.isin(HEADLINE)
    ]

    gross = s[s.cost_bps == 0].set_index("strategy")
    net = s[s.cost_bps == cost_bps].set_index("strategy")

    rows = []

    for key in HEADLINE:
        rows.append({
            "Strategy": HEADLINE[key],
            "Sharpe gross": round(gross.loc[key, "sharpe"], 2),
            f"Sharpe net at {cost_bps} bps": round(
                net.loc[key, "sharpe"], 2
            ),
            "Break-even cost (bps)": int(
                round(gross.loc[key, "break_even_bps"])
            )
        })

    return pd.DataFrame(rows)