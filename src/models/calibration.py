"""Multiclass probability calibration, always fit on validation (walk-forward out-of-sample) data."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.evaluation.metrics import CLASSES, log_loss_multiclass

EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _renorm(p):
    p = np.clip(p, EPS, None)
    return p / p.sum(axis=1, keepdims=True)


class MulticlassCalibrator:
    """method: 'temperature' (1 parameter), 'platt' (one-vs-rest sigmoid), 'isotonic' (one-vs-rest), 'none'."""

    def __init__(self, method="temperature"):
        assert method in ("none", "temperature", "platt", "isotonic")
        self.method = method

    def fit(self, proba, y):
        proba, y = np.asarray(proba, float), np.asarray(y)
        if self.method == "temperature":
            def loss(t):
                return log_loss_multiclass(y, self._temp(proba, t))
            self.T = float(minimize_scalar(loss, bounds=(0.3, 3.0), method="bounded").x)
        elif self.method in ("platt", "isotonic"):
            self.cals = []
            for k, c in enumerate(CLASSES):
                t = (y == c).astype(int)
                if self.method == "platt":
                    m = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(proba[:, [k]]), t)
                else:
                    m = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(proba[:, k], t)
                self.cals.append(m)
        return self

    @staticmethod
    def _temp(p, T):
        z = np.log(np.clip(p, EPS, 1.0)) / T
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def transform(self, proba):
        proba = np.asarray(proba, float)
        if self.method == "none":
            return proba
        if self.method == "temperature":
            return self._temp(proba, self.T)
        cols = []
        for k, m in enumerate(self.cals):
            cols.append(m.predict_proba(_logit(proba[:, [k]]))[:, 1] if self.method == "platt" else m.predict(proba[:, k]))
        return _renorm(np.column_stack(cols))


def reliability_figure(y, raw, calibrated, path, n_bins=6, title=""):
    """Reliability diagrams (one panel per outcome): raw vs calibrated, quantile bins."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.evaluation.metrics import calibration_table
    y = np.asarray(y)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for k, (c, ax) in enumerate(zip(CLASSES, axes)):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        for label, p, style in (("raw", raw, "o-"), ("calibrated", calibrated, "s-")):
            if p is None:
                continue
            t = calibration_table((y == c).astype(float), np.asarray(p)[:, k], n_bins)
            ax.plot(t["mean_predicted"], t["observed"], style, label=f"{label} (n={int(t.n.sum())})")
        ax.set_title(f"P({c})"); ax.set_xlabel("predicted"); ax.set_ylabel("observed frequency"); ax.legend(fontsize=8)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
