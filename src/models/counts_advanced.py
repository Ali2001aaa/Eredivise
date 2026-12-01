"""Count models with a pluggable mean estimator and a Poisson or Negative-Binomial (NB2) distribution.

Mean model: any sklearn-like regressor predicting E[count] (Poisson GLM, gradient boosting, CatBoost, constant).
Dispersion (NB2, var = mu + alpha*mu^2) is estimated by maximum likelihood on OUT-OF-FOLD predictions
(chronological folds inside the training window) so flexible mean models are not credited for in-sample fit.
Home, away and TOTAL counts are modelled separately; modelling the total directly captures the negative
home/away correlation that independent sides would miss.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, poisson
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.baselines import COUNT_TARGETS, SEED, y_cols
from src.evaluation.metrics import CLASSES

try:  # optional: not installed in every environment
    import catboost  # noqa: F401
    HAS_CATBOOST = True
except Exception:  # pragma: no cover
    HAS_CATBOOST = False

_EXTRA = ("h_elo", "a_elo", "d_elo", "h_rest_days", "a_rest_days", "h_congestion14", "a_congestion14", "h2h_gd")


def advanced_feature_columns(columns) -> list[str]:
    keep = [c for c in columns if c.endswith(("_ewm", "_season", "_venue10")) or c.startswith("d_") or c in _EXTRA]
    return list(dict.fromkeys(keep))


# ---------------------------------------------------------------- distributions
def nb_logpmf(y, mu, alpha):
    mu = np.clip(np.asarray(mu, float), 1e-9, None)
    n = 1.0 / np.clip(np.asarray(alpha, float), 1e-6, None)
    return nbinom.logpmf(y, n, n / (n + mu))


def fit_alpha_mle(y, mu) -> float:
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-9, None)
    res = minimize_scalar(lambda la: -np.sum(nb_logpmf(y, mu, np.exp(la))),
                          bounds=(np.log(1e-4), np.log(5.0)), method="bounded")
    return float(np.exp(res.x))


def oof_mean_predictions(factory, X: pd.DataFrame, y: np.ndarray, n_chunks: int = 4):
    """Chronological out-of-fold means: chunk k is predicted by a model fit on chunks < k (X must be date-sorted)."""
    idx = np.arange(len(X))
    chunks = np.array_split(idx, n_chunks)
    ys, mus = [], []
    for k in range(1, n_chunks):
        tr, te = np.concatenate(chunks[:k]), chunks[k]
        if len(tr) < 20:
            continue
        est = factory()
        est.fit(X.iloc[tr], y[tr])
        ys.append(y[te])
        mus.append(np.clip(est.predict(X.iloc[te]), 1e-6, None))
    return (np.concatenate(ys), np.concatenate(mus)) if ys else (y, np.full(len(y), max(y.mean(), 1e-6)))


# ---------------------------------------------------------------- mean-model factories
def constant_factory():
    return lambda: DummyRegressor(strategy="mean")


def poisson_glm_factory(alpha: float = 1.0):
    return lambda: Pipeline([("sc", StandardScaler()), ("glm", PoissonRegressor(alpha=alpha, max_iter=3000))])


def hgb_poisson_factory():
    return lambda: HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.05, max_iter=150,
                                                 l2_regularization=5.0, min_samples_leaf=20, random_state=SEED)


def catboost_poisson_factory():
    if not HAS_CATBOOST:
        raise RuntimeError("catboost is not installed (pip install catboost)")
    from catboost import CatBoostRegressor
    return lambda: CatBoostRegressor(loss_function="Poisson", iterations=300, depth=4, learning_rate=0.03,
                                     l2_leaf_reg=10, random_seed=SEED, verbose=0, allow_writing_files=False)


def _glm_features(target):
    f, a = COUNT_TARGETS[target]
    home = [f"h_{f}_ewm", f"h_{f}_season", f"h_{f}_venue10", "d_elo"]
    away = [f"a_{f}_ewm", f"a_{f}_season", f"a_{f}_venue10", "d_elo"]
    if a:
        home += [f"a_{a}_ewm", f"a_{a}_season"]
        away += [f"h_{a}_ewm", f"h_{a}_season"]
    return home, away


class CountModel:
    """fit(train, target); predict(df) -> {'home','away','total'} means; logpmf/ppf use the fitted dispersion."""

    def __init__(self, name, mean_factory, dist="poisson", features="glm", wide_cols=None):
        assert dist in ("poisson", "nb") and features in ("glm", "wide", "const")
        self.name, self.factory, self.dist, self.features, self.wide_cols = name, mean_factory, dist, features, wide_cols

    def __getstate__(self):
        state = self.__dict__.copy()
        state["factory"] = None            # factories are lambdas; fitted models can still predict
        return state

    def _cols(self, target, side):
        if self.features == "const":
            return ["d_elo"]
        if self.features == "wide":
            return self.wide_cols
        h, a = _glm_features(target)
        return {"home": h, "away": a, "total": list(dict.fromkeys(h + a))}[side]

    def fit(self, train: pd.DataFrame, target: str):
        yh, ya = y_cols(target)
        train = train.dropna(subset=[yh, ya]).sort_values("date_utc")
        self.target, self.models, self.cols, self.alpha, self.n_dropped = target, {}, {}, {}, 0
        ys = {"home": train[yh].to_numpy(float), "away": train[ya].to_numpy(float),
              "total": (train[yh] + train[ya]).to_numpy(float)}
        for side in ("home", "away", "total"):
            cols = self._cols(target, side)
            d = train.dropna(subset=cols) if self.features != "wide" else train
            self.n_dropped = max(self.n_dropped, len(train) - len(d))
            y = ys[side][train.index.get_indexer(d.index)]
            X = d[cols]
            est = self.factory()
            est.fit(X, y)
            self.models[side], self.cols[side] = est, cols
            if self.dist == "nb":
                yo, mo = oof_mean_predictions(self.factory, X, y)
                self.alpha[side] = fit_alpha_mle(yo, mo)
            else:
                self.alpha[side] = 0.0
        return self

    def predict(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        out = {}
        for side, est in self.models.items():
            cols = self.cols[side]
            mu = np.full(len(df), np.nan)
            ok = (df[cols].notna().all(axis=1) if self.features != "wide" else pd.Series(True, index=df.index)).to_numpy()
            if ok.any():
                mu[ok] = np.clip(est.predict(df.loc[ok, cols]), 1e-6, None)
            out[side] = mu
        return out

    def logpmf(self, side, y, mu):
        return nb_logpmf(y, mu, self.alpha[side]) if self.dist == "nb" else poisson.logpmf(y, mu)

    def _dist(self, side, mu):
        mu = max(float(mu), 1e-9)
        if self.dist == "nb":
            n = 1.0 / max(self.alpha[side], 1e-6)
            return nbinom(n, n / (n + mu))
        return poisson(mu)

    def ppf(self, side, q, mu) -> float:
        return float(self._dist(side, mu).ppf(q))

    def prob_over(self, side, line, mu) -> float:
        """P(count > line) for a half-integer line, e.g. line 9.5 -> P(count >= 10)."""
        return float(self._dist(side, mu).sf(np.floor(line)))


# ---------------------------------------------------------------- outcome classifier (tree models)
class GBOutcome:
    """Gradient-boosted 1X2 classifier. `factory` returns an sklearn-like classifier with predict_proba
    (HistGradientBoostingClassifier by default, CatBoostClassifier when available)."""

    def __init__(self, name, factory, cols):
        self.name, self.factory, self.cols = name, factory, cols

    def fit(self, train):
        d = train.dropna(subset=["y_result"])
        self.est = self.factory()
        self.est.fit(d[self.cols], d["y_result"])
        self.order = [list(self.est.classes_).index(c) for c in CLASSES]
        return self

    def predict_proba(self, df):
        return self.est.predict_proba(df[self.cols])[:, self.order]


def hgb_classifier_factory():
    return lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                  l2_regularization=5.0, min_samples_leaf=20, random_state=SEED)


def catboost_classifier_factory():
    if not HAS_CATBOOST:
        raise RuntimeError("catboost is not installed (pip install catboost)")
    from catboost import CatBoostClassifier
    return lambda: CatBoostClassifier(loss_function="MultiClass", iterations=300, depth=4, learning_rate=0.03,
                                      l2_leaf_reg=10, random_seed=SEED, verbose=0, allow_writing_files=False)
