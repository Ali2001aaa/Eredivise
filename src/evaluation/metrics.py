"""Evaluation metrics. All functions are pure and take plain arrays."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

CLASSES = ["H", "D", "A"]
EPS = 1e-12


def _onehot(y, classes=CLASSES):
    idx = np.array([classes.index(v) for v in y])
    out = np.zeros((len(idx), len(classes)))
    out[np.arange(len(idx)), idx] = 1.0
    return out, idx


def log_loss_multiclass(y, proba, classes=CLASSES) -> float:
    _, idx = _onehot(y, classes)
    p = np.clip(np.asarray(proba, float), EPS, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(idx)), idx])))


def brier_multiclass(y, proba, classes=CLASSES) -> float:
    oh, _ = _onehot(y, classes)
    return float(np.mean(np.sum((np.asarray(proba, float) - oh) ** 2, axis=1)))


def classification_report_1x2(y, proba) -> dict:
    proba = np.asarray(proba, float)
    pred = np.array(CLASSES)[proba.argmax(axis=1)]
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=CLASSES, average="macro", zero_division=0)
    return {"n": len(y), "accuracy": float(np.mean(pred == np.asarray(y))), "precision_macro": float(p),
            "recall_macro": float(r), "f1_macro": float(f), "log_loss": log_loss_multiclass(y, proba),
            "brier": brier_multiclass(y, proba)}


def confusion(y, proba) -> pd.DataFrame:
    pred = np.array(CLASSES)[np.asarray(proba, float).argmax(axis=1)]
    return pd.DataFrame(confusion_matrix(y, pred, labels=CLASSES),
                        index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES])


def binary_log_loss(y, p) -> float:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def binary_brier(y, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def calibration_table(y_binary, p, n_bins: int = 5) -> pd.DataFrame:
    """Quantile bins of predicted probability vs observed frequency."""
    d = pd.DataFrame({"y": np.asarray(y_binary, float), "p": np.asarray(p, float)})
    d["bin"] = pd.qcut(d["p"], q=min(n_bins, d["p"].nunique()), duplicates="drop")
    g = d.groupby("bin", observed=True).agg(n=("y", "size"), mean_predicted=("p", "mean"), observed=("y", "mean"))
    g["gap"] = g["observed"] - g["mean_predicted"]
    return g.reset_index(drop=True)


def count_metrics(y, mu) -> dict:
    """Point-forecast errors plus the mean Poisson log score of the full predicted distribution."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return {"n": len(y), "mae": float(np.mean(np.abs(y - mu))), "rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
            "mean_error": float(np.mean(mu - y)),
            "poisson_log_score": float(np.mean(poisson.logpmf(y, np.clip(mu, 1e-9, None))))}


def poisson_interval_coverage(y, mu, level: float = 0.8) -> float:
    """Share of outcomes inside the central Poisson interval implied by mu (nominal = level)."""
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-9, None)
    lo = poisson.ppf((1 - level) / 2, mu)
    hi = poisson.ppf(1 - (1 - level) / 2, mu)
    return float(np.mean((y >= lo) & (y <= hi)))


def per_match_log_loss(y, proba, classes=CLASSES) -> np.ndarray:
    _, idx = _onehot(y, classes)
    p = np.clip(np.asarray(proba, float), EPS, 1.0)
    return -np.log(p[np.arange(len(idx)), idx])


def paired_bootstrap(loss_a, loss_b, n_boot: int = 2000, seed: int = 42) -> dict:
    """Paired bootstrap of mean(loss_a - loss_b) over matches. Negative = A better (lower loss).
    Matches are resampled independently, which ignores serial correlation: treat the CI as optimistic."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": len(d), "mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "share_boot_a_better": float((means < 0).mean())}


def count_metrics_dist(y, mu, alpha, kind: str, level: float = 0.8) -> dict:
    """Metrics for a count forecast with Poisson (alpha ignored) or NB2 (var = mu + alpha*mu^2) distribution."""
    from scipy.stats import nbinom
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-9, None)
    alpha = np.broadcast_to(np.asarray(alpha, float), mu.shape)
    if kind == "nb":
        n = 1.0 / np.clip(alpha, 1e-6, None)
        p = n / (n + mu)
        logp = nbinom.logpmf(y, n, p)
        lo, hi = nbinom.ppf((1 - level) / 2, n, p), nbinom.ppf(1 - (1 - level) / 2, n, p)
    else:
        logp = poisson.logpmf(y, mu)
        lo, hi = poisson.ppf((1 - level) / 2, mu), poisson.ppf(1 - (1 - level) / 2, mu)
    return {"n": len(y), "mae": float(np.mean(np.abs(y - mu))), "rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
            "mean_error": float(np.mean(mu - y)), "log_score": float(np.mean(logp)),
            f"coverage_{int(level * 100)}": float(np.mean((y >= lo) & (y <= hi)))}


def count_logpmf(y, mu, alpha, kind: str) -> np.ndarray:
    from scipy.stats import nbinom
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-9, None)
    if kind == "nb":
        n = 1.0 / np.clip(np.broadcast_to(np.asarray(alpha, float), mu.shape), 1e-6, None)
        return nbinom.logpmf(y, n, n / (n + mu))
    return poisson.logpmf(y, mu)


def per_match_binary_log_loss(y, p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))
