"""Step 5b: models, walk-forward validation and hyperparameter choice (development period only).

Run from the project root:
    python -m src.ml_models                      # all models, all horizons
    python -m src.ml_models logistic tree        # some models
    python -m src.ml_models xgboost --horizon 5  # one horizon
The test period (2020 onwards) is never loaded here: it is used once, in step 6.
Every (model, hyperparameters, horizon) result is saved when finished, so an interrupted run can be restarted.
"""
import argparse
import hashlib
import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.utils import ROOT, load_config, set_seed

MODELS = ["logistic", "tree", "xgboost", "neural_net", "gaussian_process"]


def param_list(name, grid):
    """All combinations of the grid: list entries are searched, scalar entries are fixed settings."""
    g = grid[name]
    options = [v if isinstance(v, list) else [v] for v in g.values()]
    return [dict(zip(g, combo)) for combo in itertools.product(*options)]


def build(name, params, seed):
    if name == "logistic":
        est = LogisticRegression(C=params["C"], max_iter=1000)
    elif name == "tree":
        est = DecisionTreeClassifier(max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
                                     random_state=seed)
    elif name == "xgboost":
        est = XGBClassifier(max_depth=params["max_depth"], learning_rate=params["learning_rate"],
                            n_estimators=params["n_estimators"], random_state=seed, n_jobs=4,
                            eval_metric="logloss", verbosity=0)
    elif name == "neural_net":
        est = MLPClassifier(hidden_layer_sizes=tuple(params["hidden_layers"]), alpha=params["alpha"],
                            max_iter=params["max_iter"], random_state=seed)
    elif name == "gaussian_process":
        est = GaussianProcessClassifier(kernel=ConstantKernel(1.0) * RBF(1.0), random_state=seed)
    else:
        raise ValueError(name)
    return make_pipeline(StandardScaler(), est)


def walk_forward_folds(df, h, cfg):
    """Validate on each year from first_validation_year to the last development year; train on earlier years
    whose trades ended at least `embargo_calendar_days` before the validation year starts."""
    ml = cfg["ml"]
    year = pd.to_datetime(df["signal_date"]).dt.year
    exit_date = pd.to_datetime(df[f"exit_date_{h}"])
    last_year = pd.Timestamp(cfg["split"]["development_end"]).year
    for y in range(ml["first_validation_year"], last_year + 1):
        val_start = pd.Timestamp(year=y, month=1, day=1)
        train = (year < y) & (exit_date <= val_start - pd.Timedelta(days=ml["embargo_calendar_days"]))
        yield y, np.flatnonzero(train.to_numpy()), np.flatnonzero((year == y).to_numpy())


def evaluate(model, name, X, y, pnl, tr, va, cfg, seed_fold):
    rng = np.random.RandomState(seed_fold)
    if name == "gaussian_process" and len(tr) > cfg["ml"]["gp_train_sample"]:
        tr = rng.choice(tr, cfg["ml"]["gp_train_sample"], replace=False)
    model.fit(X[tr], y[tr])
    # predict in chunks: the Gaussian process builds a (rows x training sample) matrix and would run out of memory otherwise
    p = np.concatenate([model.predict_proba(X[va[i:i + 5000]])[:, 1] for i in range(0, len(va), 5000)])
    p = np.clip(p, 1e-6, 1 - 1e-6)
    take = p > cfg["ml"]["decision_threshold"]
    return {"n_train": len(tr), "n_val": len(va), "log_loss": log_loss(y[va], p),
            "auc": roc_auc_score(y[va], p) if len(np.unique(y[va])) == 2 else np.nan,
            "accuracy": accuracy_score(y[va], take), "n_taken": int(take.sum()),
            "mean_pnl_all": float(pnl[va].mean()),
            "mean_pnl_taken": float(pnl[va][take].mean()) if take.any() else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=MODELS)
    ap.add_argument("--horizon", type=int, default=None)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    seed = cfg["project"]["seed"]
    res = ROOT / "results"
    tag = hashlib.sha1(json.dumps(cfg["ml"], sort_keys=True, default=str).encode()).hexdigest()[:8]
    cache = res / "ml_cache" / tag
    cache.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / "data" / "ml_dataset.csv.gz")
    df = df[pd.to_datetime(df.signal_date) <= pd.Timestamp(cfg["split"]["development_end"])].reset_index(drop=True)
    X = df[cfg["ml"]["features"]].to_numpy(dtype=float)
    horizons = [args.horizon] if args.horizon else cfg["labels"]["horizons_days"]
    print(f"development rows: {len(df)}", flush=True)

    for h in horizons:
        y, pnl = df[f"y_{h}"].to_numpy(), df[f"pnl_{h}"].to_numpy()
        folds = list(walk_forward_folds(df, h, cfg))
        for name in args.models:
            for params in param_list(name, cfg["ml"]["grids"]):
                key = hashlib.sha1(json.dumps([name, params, h], sort_keys=True).encode()).hexdigest()[:10]
                path = cache / f"{key}.json"
                if path.exists():
                    continue
                t0 = time.time()
                rows = []
                for yr, tr, va in folds:
                    fold_path = cache / f"{key}_{yr}.part"      # each fold is saved, so a slow configuration can be resumed
                    if fold_path.exists():
                        rows.append(json.load(open(fold_path)))
                        continue
                    r = evaluate(build(name, params, seed), name, X, y, pnl, tr, va, cfg, seed + yr)
                    r.update(model=name, params=json.dumps(params), horizon=h, val_year=yr)
                    json.dump(r, open(fold_path, "w"), default=float)
                    rows.append(r)
                json.dump(rows, open(path, "w"), default=float)
                m = pd.DataFrame(rows)
                print(f"h={h} {name} {params}: log loss {m.log_loss.mean():.4f}, auc {m.auc.mean():.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    summarise(cfg, res, cache)


def summarise(cfg, res, cache):
    rows = [r for f in cache.glob("*.json") for r in json.load(open(f))]
    if not rows:
        return
    cv = pd.DataFrame(rows)
    cv.to_csv(res / "ml_cv_results.csv", index=False)
    agg = (cv.groupby(["model", "horizon", "params"])
             .agg(log_loss=("log_loss", "mean"), auc=("auc", "mean"), accuracy=("accuracy", "mean"),
                  mean_pnl_all=("mean_pnl_all", "mean"), mean_pnl_taken=("mean_pnl_taken", "mean"),
                  n_taken=("n_taken", "sum"), n_val=("n_val", "sum"), folds=("val_year", "nunique"))
             .reset_index())
    best = agg.loc[agg.groupby(["model", "horizon"]).log_loss.idxmin()]
    best.to_csv(res / "ml_best_by_model.csv", index=False)
    json.dump({f"{r.model}|{r.horizon}": json.loads(r.params) for r in best.itertuples()},
              open(res / "ml_selected_hyperparameters.json", "w"), indent=2)
    pd.set_option("display.width", 220)
    print("\nBest hyperparameters per model and horizon (development, out-of-fold):")
    print(best.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
