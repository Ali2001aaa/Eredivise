"""Permutation importance on out-of-sample data: increase in log loss when one feature is shuffled."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import log_loss_multiclass


def permutation_importance_logloss(predict_fn, X: pd.DataFrame, y, features, n_repeats: int = 10, seed: int = 42):
    rng = np.random.default_rng(seed)
    base = log_loss_multiclass(y, predict_fn(X))
    rows = []
    for f in features:
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[f] = rng.permutation(Xp[f].to_numpy())
            deltas.append(log_loss_multiclass(y, predict_fn(Xp)) - base)
        rows.append({"feature": f, "importance": float(np.mean(deltas)), "std": float(np.std(deltas))})
    out = pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
    out.attrs["baseline_log_loss"] = base
    return out
