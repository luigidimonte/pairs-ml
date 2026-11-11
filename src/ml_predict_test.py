"""Step 6a: final models, fitted on the whole development period, predict the test period (once).

Run from the project root:  python -m src.ml_predict_test [model ...]
Hyperparameters come from results/ml_selected_hyperparameters.json (chosen in step 5 on development data).
Training rows: signal date up to development_end and a trade that ended at least embargo_calendar_days before test_start.
Output: results/ml_test_predictions.csv.gz (probability of a positive gross P&L for every signal day of the test period).
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

from src.ml_models import MODELS, build
from src.utils import ROOT, load_config, set_seed

KEYS = ["country", "formation_start", "ticker_a", "ticker_b", "signal_date", "days_in_trading"]


def main():
    warnings.filterwarnings("ignore")
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    seed = cfg["project"]["seed"]
    models = sys.argv[1:] or MODELS
    chosen = json.load(open(ROOT / "results" / "ml_selected_hyperparameters.json"))
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    dev_end = pd.Timestamp(cfg["split"]["development_end"])
    df = pd.read_csv(ROOT / "data" / "ml_dataset.csv.gz")
    sig = pd.to_datetime(df["signal_date"])
    test = sig >= test_start
    out_path = ROOT / "results" / "ml_test_predictions.csv.gz"
    out = pd.read_csv(out_path) if out_path.exists() else df.loc[test, KEYS].reset_index(drop=True)
    X_test = df.loc[test, cfg["ml"]["features"]].to_numpy(float)
    for name in models:
        for h in cfg["labels"]["horizons_days"]:
            col = f"p_{name}_{h}"
            if col in out.columns:
                continue
            exit_date = pd.to_datetime(df[f"exit_date_{h}"])
            train = (sig <= dev_end) & (exit_date <= test_start - pd.Timedelta(days=cfg["ml"]["embargo_calendar_days"]))
            idx = np.flatnonzero(train.to_numpy())
            if name == "gaussian_process" and len(idx) > cfg["ml"]["gp_train_sample"]:
                idx = np.random.RandomState(seed).choice(idx, cfg["ml"]["gp_train_sample"], replace=False)
            model = build(name, chosen[f"{name}|{h}"], seed)
            model.fit(df.loc[idx, cfg["ml"]["features"]].to_numpy(float), df.loc[idx, f"y_{h}"].to_numpy())
            p = np.concatenate([model.predict_proba(X_test[i:i + 5000])[:, 1] for i in range(0, len(X_test), 5000)])
            out[col] = np.clip(p, 1e-6, 1 - 1e-6)
            print(f"{name} h={h}: trained on {len(idx)} rows, predicted {len(p)} test rows", flush=True)
            out.to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
