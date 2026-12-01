"""Baseline models (Phase 2). Deliberately simple; Phase 3 must beat them on out-of-sample data to be kept.
Every count model exposes fit(train_df, target) and predict_mu(df) -> (mu_home, mu_away)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import CLASSES

SEED = 42

# target -> (metric the team produces, metric it concedes or None). fouls/cards have no reliable "against".
COUNT_TARGETS = {
    "goals": ("gf", "ga"), "shots": ("shots", "shots_against"),
    "shots_on_target": ("sot", "sot_against"), "corners": ("corners", "corners_against"),
    "fouls": ("fouls", None), "yellow_cards": ("yellow", None), "red_cards": ("red", None),
}
OUTCOME_FEATURES = ["d_elo", "d_pts_ewm", "d_pts_season", "d_gf_ewm", "d_ga_ewm", "d_shots_ewm",
                    "d_sot_ewm", "h_pts_venue10", "a_pts_venue10", "h_rest_days", "a_rest_days", "h2h_gd"]


def y_cols(target):
    if target == "goals":
        return "y_home_goals", "y_away_goals"
    return f"y_home_{target}", f"y_away_{target}"


# ------------------------------------------------------------------ score distribution
def scoreline_matrix(mu_h, mu_a, max_goals: int = 15) -> np.ndarray:
    """P(home=i, away=j) under independent Poisson, renormalised over the truncated grid."""
    k = np.arange(max_goals + 1)
    ph = poisson.pmf(k[None, :], np.asarray(mu_h, float)[:, None])
    pa = poisson.pmf(k[None, :], np.asarray(mu_a, float)[:, None])
    m = ph[:, :, None] * pa[:, None, :]
    return m / m.sum(axis=(1, 2), keepdims=True)


def derived_markets(m: np.ndarray, lines=(1.5, 2.5, 3.5)) -> pd.DataFrame:
    i = np.arange(m.shape[1])[:, None]
    j = np.arange(m.shape[2])[None, :]
    out = {"p_home": (m * (i > j)).sum((1, 2)), "p_draw": (m * (i == j)).sum((1, 2)),
           "p_away": (m * (i < j)).sum((1, 2)), "p_btts": (m * ((i > 0) & (j > 0))).sum((1, 2))}
    for line in lines:
        out[f"p_over_{line}"] = (m * ((i + j) > line)).sum((1, 2))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ count baselines
class _CountBase:
    name = "base"

    def _need(self, target):
        return []

    def fit(self, df, target):
        self.target = target
        return self


class LeagueMeanCount(_CountBase):
    """Home/away league average: separate constant for home and away counts."""
    name = "league_home_away_mean"

    def fit(self, df, target):
        super().fit(df, target)
        yh, ya = y_cols(target)
        self.mu_h, self.mu_a = df[yh].mean(), df[ya].mean()
        return self

    def predict_mu(self, df):
        return np.full(len(df), self.mu_h), np.full(len(df), self.mu_a)


class PooledMeanCount(_CountBase):
    """League average: one constant for both sides."""
    name = "league_pooled_mean"

    def fit(self, df, target):
        super().fit(df, target)
        yh, ya = y_cols(target)
        self.mu = float(np.nanmean(np.concatenate([df[yh], df[ya]])))
        return self

    def predict_mu(self, df):
        return np.full(len(df), self.mu), np.full(len(df), self.mu)


class RollingMeanCount(_CountBase):
    """Team rolling averages (last 10, shrunk to league mean): mean of own production and opponent concession."""
    name = "team_rolling_mean_w10"

    def fit(self, df, target):
        super().fit(df, target)
        self.f, self.a = COUNT_TARGETS[target]
        return self

    def predict_mu(self, df):
        if self.a is None:
            return df[f"h_{self.f}_w10"].to_numpy(float), df[f"a_{self.f}_w10"].to_numpy(float)
        return ((df[f"h_{self.f}_w10"] + df[f"a_{self.a}_w10"]).to_numpy(float) / 2,
                (df[f"a_{self.f}_w10"] + df[f"h_{self.a}_w10"]).to_numpy(float) / 2)


class PoissonRegressionCount(_CountBase):
    """Separate L2-regularised Poisson GLMs for home and away counts (alpha fixed, untuned)."""
    name = "poisson_regression"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def _feats(self, target):
        f, a = COUNT_TARGETS[target]
        home = [f"h_{f}_ewm", f"h_{f}_season", f"h_{f}_venue10", "d_elo"]
        away = [f"a_{f}_ewm", f"a_{f}_season", f"a_{f}_venue10", "d_elo"]
        if a:
            home += [f"a_{a}_ewm", f"a_{a}_season"]
            away += [f"h_{a}_ewm", f"h_{a}_season"]
        return home, away

    def _pipe(self):
        return Pipeline([("sc", StandardScaler()), ("glm", PoissonRegressor(alpha=self.alpha, max_iter=3000))])

    def fit(self, df, target):
        super().fit(df, target)
        self.fh, self.fa = self._feats(target)
        yh, ya = y_cols(target)
        self.n_dropped = 0
        self.mh, self.ma = self._pipe(), self._pipe()
        for model, feats, y in ((self.mh, self.fh, yh), (self.ma, self.fa, ya)):
            d = df.dropna(subset=feats + [y])
            self.n_dropped = max(self.n_dropped, len(df) - len(d))
            model.fit(d[feats], d[y])
        return self

    def predict_mu(self, df):
        def run(model, feats):
            out = np.full(len(df), np.nan)
            ok = df[feats].notna().all(axis=1).to_numpy()
            if ok.any():
                out[ok] = model.predict(df.loc[ok, feats])
            return out
        return run(self.mh, self.fh), run(self.ma, self.fa)


def all_count_baselines():
    return [PooledMeanCount(), LeagueMeanCount(), RollingMeanCount(), PoissonRegressionCount()]


# ------------------------------------------------------------------ outcome baselines
class LeagueFrequencyOutcome:
    name = "league_frequency"

    def fit(self, df):
        self.p = np.array([(df["y_result"] == c).mean() for c in CLASSES])
        return self

    def predict_proba(self, df):
        return np.tile(self.p, (len(df), 1))


class PoissonOutcome:
    """1X2 derived from a count model's expected goals through an independent-Poisson scoreline grid."""
    def __init__(self, count_model):
        self.cm = count_model
        self.name = f"outcome_from_{count_model.name}_goals"

    def fit(self, df):
        self.cm.fit(df, "goals")
        return self

    def predict_proba(self, df):
        mu_h, mu_a = self.cm.predict_mu(df)
        mk = derived_markets(scoreline_matrix(mu_h, mu_a))
        return mk[["p_home", "p_draw", "p_away"]].to_numpy()


class LogRegOutcome:
    """Multinomial logistic regression (lbfgs) on a small, fixed feature set."""
    name = "multinomial_logreg"

    def __init__(self, features=None, C: float = 1.0):
        self.features, self.C = features or OUTCOME_FEATURES, C

    def fit(self, df):
        d = df.dropna(subset=self.features + ["y_result"])
        self.n_dropped = len(df) - len(d)
        self.pipe = Pipeline([("sc", StandardScaler()),
                              ("lr", LogisticRegression(C=self.C, max_iter=3000, random_state=SEED))])
        self.pipe.fit(d[self.features], d["y_result"])
        self.order = [list(self.pipe.classes_).index(c) for c in CLASSES]
        return self

    def predict_proba(self, df):
        out = np.full((len(df), 3), np.nan)
        ok = df[self.features].notna().all(axis=1).to_numpy()
        if ok.any():
            out[ok] = self.pipe.predict_proba(df.loc[ok, self.features])[:, self.order]
        return out
