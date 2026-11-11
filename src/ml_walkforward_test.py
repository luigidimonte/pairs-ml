"""Step 7b: walk-forward extension. Models are refitted every test year with past data only.

Run from the project root:  python -m src.ml_walkforward_test [model ...]
For test year Y: train on every row whose trade ended at least embargo_calendar_days before 1 January of Y
(development period plus earlier test years), with the hyperparameters chosen in step 5; predict year Y.
Each (model, horizon, year) is saved when finished, so an interrupted run can be restarted.
Output: results/ml_wf_predictions.csv.gz (same layout as ml_test_predictions.csv.gz).
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

from src.ml_models import build
from src.ml_predict_test import KEYS
from src.utils import ROOT, load_config, set_seed


def main():
    warnings.filterwarnings("ignore")
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    seed = cfg["project"]["seed"]
    models = sys.argv[1:] or cfg["robustness"]["walk_forward_models"]
    chosen = json.load(open(ROOT / "results" / "ml_selected_hyperparameters.json"))
    cache = ROOT / "results" / "ml_wf_cache"
    cache.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "ml_dataset.csv.gz")
    sig = pd.to_datetime(df["signal_date"])
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    years = sorted(sig[sig >= test_start].dt.year.unique())
    out = df.loc[sig >= test_start, KEYS].reset_index(drop=True)
    feats = cfg["ml"]["features"]
    for name in models:
        for h in cfg["labels"]["horizons_days"]:
            exit_date = pd.to_datetime(df[f"exit_date_{h}"])
            col = np.full(len(df), np.nan)
            for y in years:
                f = cache / f"{name}_{h}_{y}.npy"
                pred_rows = np.flatnonzero((sig.dt.year == y).to_numpy())
                if f.exists():
                    col[pred_rows] = np.load(f)
                    continue
                start = pd.Timestamp(year=y, month=1, day=1)
                train = np.flatnonzero(((sig < start) & (exit_date <= start - pd.Timedelta(days=cfg["ml"]["embargo_calendar_days"]))).to_numpy())
                if name == "gaussian_process" and len(train) > cfg["ml"]["gp_train_sample"]:
                    train = np.random.RandomState(seed + y).choice(train, cfg["ml"]["gp_train_sample"], replace=False)
                model = build(name, chosen[f"{name}|{h}"], seed)
                model.fit(df.loc[train, feats].to_numpy(float), df.loc[train, f"y_{h}"].to_numpy())
                X = df.loc[pred_rows, feats].to_numpy(float)
                p = np.concatenate([model.predict_proba(X[i:i + 5000])[:, 1] for i in range(0, len(X), 5000)])
                p = np.clip(p, 1e-6, 1 - 1e-6)
                np.save(f, p)
                col[pred_rows] = p
                print(f"{name} h={h} year {y}: trained on {len(train)} rows", flush=True)
            out[f"p_{name}_{h}"] = col[(sig >= test_start).to_numpy()]
    path = ROOT / "results" / "ml_wf_predictions.csv.gz"
    if path.exists():
        try:
            old = pd.read_csv(path)
        except EOFError:
            old = pd.DataFrame()                                  # broken file from an interrupted run: rebuilt from the cache below
        for c in old.columns:
            if c.startswith("p_") and c not in out.columns:
                out[c] = old[c].to_numpy()
    tmp = path.with_name("ml_wf_predictions.tmp.csv.gz")      # write to a temporary file, then rename: a stopped run cannot leave a broken file
    out.to_csv(tmp, index=False)
    tmp.replace(path)
    print("saved", path.name, out.shape)


if __name__ == "__main__":
    main()
