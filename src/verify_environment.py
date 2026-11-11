"""Check that the current Python environment reproduces the step 5 validation results.

Step 5 ran on a different machine (Linux, Python 3.10) whose package versions were not recorded.
This script re-computes, with the current environment, the out-of-fold metrics of the selected
hyperparameters of every model and horizon (development period only, the test period is never loaded),
and compares them with the saved results/ml_cv_results.csv. It reuses the frozen functions of
src/ml_models.py without changing them.

Run from the project root:
    python -m src.verify_environment
Each (model, horizon, validation year) is saved when finished, so an interrupted run can be restarted.
Output: results/environment_check.csv (one row per model, horizon and validation year).
"""
import json
import time
import warnings

import pandas as pd

from src.ml_models import MODELS, build, evaluate, walk_forward_folds
from src.utils import ROOT, load_config, set_seed


def main():
    warnings.filterwarnings("ignore")
    cfg = load_config()
    seed = cfg["project"]["seed"]
    set_seed(seed)
    res = ROOT / "results"
    cache = res / "env_check_cache"
    cache.mkdir(exist_ok=True)

    # saved results and the hyperparameters chosen in step 5
    saved = pd.read_csv(res / "ml_cv_results.csv")
    selected = json.load(open(res / "ml_selected_hyperparameters.json"))

    # same development data as step 5
    df = pd.read_csv(ROOT / "data" / "ml_dataset.csv.gz")
    df = df[pd.to_datetime(df.signal_date) <= pd.Timestamp(cfg["split"]["development_end"])].reset_index(drop=True)
    X = df[cfg["ml"]["features"]].to_numpy(dtype=float)

    rows = []
    for h in cfg["labels"]["horizons_days"]:
        y, pnl = df[f"y_{h}"].to_numpy(), df[f"pnl_{h}"].to_numpy()
        folds = list(walk_forward_folds(df, h, cfg))
        for name in MODELS:
            params = selected[f"{name}|{h}"]
            for yr, tr, va in folds:
                part = cache / f"{name}_{h}_{yr}.json"
                if part.exists():
                    rows.append(json.load(open(part)))
                    continue
                t0 = time.time()
                r = evaluate(build(name, params, seed), name, X, y, pnl, tr, va, cfg, seed + yr)
                # the saved result of the same model, hyperparameters, horizon and year
                old = saved[(saved.model == name) & (saved.horizon == h) & (saved.val_year == yr)
                            & (saved.params == json.dumps(params))].iloc[0]
                row = {"model": name, "horizon": h, "val_year": yr,
                       "log_loss_saved": float(old.log_loss), "log_loss_now": r["log_loss"],
                       "auc_saved": float(old.auc), "auc_now": r["auc"],
                       "n_taken_saved": int(old.n_taken), "n_taken_now": r["n_taken"]}
                json.dump(row, open(part, "w"), default=float)
                rows.append(row)
                print(f"h={h} {name} {yr}: log loss saved {row['log_loss_saved']:.6f} now {row['log_loss_now']:.6f} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    out = pd.DataFrame(rows)
    out["log_loss_diff"] = out.log_loss_now - out.log_loss_saved
    out["auc_diff"] = out.auc_now - out.auc_saved
    out.to_csv(res / "environment_check.csv", index=False)
    summary = out.groupby(["model", "horizon"]).agg(max_abs_log_loss_diff=("log_loss_diff", lambda s: s.abs().max()),
                                                     max_abs_auc_diff=("auc_diff", lambda s: s.abs().max()))
    print("\nLargest difference per model and horizon (saved vs now):")
    print(summary.to_string())


if __name__ == "__main__":
    main()
