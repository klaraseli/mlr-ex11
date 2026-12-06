"""The tuned pipeline, shared by worker.py (the Optuna study) and refit.py.

Target: log1p(wait_s). Model: HistGradientBoostingRegressor with the MAE loss
on the feature groups a trial switches on (req_ is always on).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DAY = 86400
GROUPS = ["cal", "uid", "sys", "que", "usr", "w1h", "w6h", "w24h", "w7d"]   # switchable; req_ always on
# Validation months: (start day, end day); each trained on all jobs before its start.
VAL_MONTHS = {"aug": (212, 243), "sep": (243, 273), "oct": (273, 304)}
SEED = 0


def load(path):
    return pd.read_csv(path)


def suggest(trial):
    """The whole pipeline as one set of parameters: feature groups + model."""
    params = {f"use_{g}": trial.suggest_categorical(f"use_{g}", [True, False]) for g in GROUPS}
    params["learning_rate"] = trial.suggest_float("learning_rate", 0.03, 0.3, log=True)
    params["max_iter"] = trial.suggest_int("max_iter", 50, 300, step=50)
    params["max_leaf_nodes"] = trial.suggest_int("max_leaf_nodes", 15, 127, log=True)
    params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 20, 500, log=True)
    params["l2_regularization"] = trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True)
    return params


def columns(df, params):
    prefixes = ["req_"] + [f"{g}_" for g in GROUPS if params[f"use_{g}"]]
    return [c for c in df.columns if any(c.startswith(p) for p in prefixes)]


def make_model(params):
    return HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=params["learning_rate"], max_iter=params["max_iter"],
        max_leaf_nodes=params["max_leaf_nodes"], min_samples_leaf=params["min_samples_leaf"],
        l2_regularization=params["l2_regularization"], early_stopping=False, random_state=SEED)


def target(df):
    return np.log1p(df["wait_s"].to_numpy())


def validate(df, params, max_train_rows=None):
    """Mean MAE over the three validation months (time-based, train on all earlier jobs).

    max_train_rows: optional random subsample of each training set, to keep a
    trial at tens of seconds (fixed seed, so a trial is reproducible).
    """
    cols, t, y = columns(df, params), df["t_submit_s"].to_numpy(), target(df)
    maes = {}
    for name, (start, end) in VAL_MONTHS.items():
        tr = np.flatnonzero(t < start * DAY)
        va = np.flatnonzero((t >= start * DAY) & (t < end * DAY))
        if max_train_rows and len(tr) > max_train_rows:
            tr = np.sort(np.random.default_rng(SEED).choice(tr, max_train_rows, replace=False))
        model = make_model(params).fit(df.iloc[tr][cols], y[tr])
        maes[name] = float(np.mean(np.abs(model.predict(df.iloc[va][cols]) - y[va])))
    return float(np.mean(list(maes.values()))), maes
