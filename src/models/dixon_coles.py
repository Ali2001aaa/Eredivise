"""Dixon-Coles (1997) score model with time decay and ridge shrinkage.

  mu_home = exp(c + gamma + att[home] + dfn[away]),  mu_away = exp(c + att[away] + dfn[home])
att = attacking strength; dfn = defensive LEAKINESS (higher = concedes more). att and dfn are centred to mean 0.
Low-score dependence correction tau(i,j; rho) on (0,0),(0,1),(1,0),(1,1). Matches are weighted
0.5 ** (age_days / half_life_days). Teams unseen in training get att = dfn = 0 (league average), which is an
assumption; their count is exposed as n_unseen_last_predict. Hyper-parameters are fixed, not tuned.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from src.models.baselines import derived_markets

RHO_BOUNDS = (-0.3, 0.3)


def _tau(i, j, mu_h, mu_a, rho):
    t = np.ones_like(mu_h)
    t = np.where((i == 0) & (j == 0), 1 - mu_h * mu_a * rho, t)
    t = np.where((i == 0) & (j == 1), 1 + mu_h * rho, t)
    t = np.where((i == 1) & (j == 0), 1 + mu_a * rho, t)
    t = np.where((i == 1) & (j == 1), 1 - rho, t)
    return np.clip(t, 1e-6, None)


class DixonColes:
    name = "dixon_coles"

    def __init__(self, half_life_days: float = 365.0, ridge: float = 1.0, max_goals: int = 12):
        self.half_life, self.ridge, self.max_goals = half_life_days, ridge, max_goals

    # -- fitting
    def fit(self, train: pd.DataFrame, ref_date: str | None = None):
        teams = sorted(set(train["home"]) | set(train["away"]))
        self.idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        h = train["home"].map(self.idx).to_numpy()
        a = train["away"].map(self.idx).to_numpy()
        hg = train["y_home_goals"].to_numpy(float)
        ag = train["y_away_goals"].to_numpy(float)
        dates = pd.to_datetime(train["date_utc"].str[:10])
        ref = pd.Timestamp(ref_date[:10]) if ref_date else dates.max() + pd.Timedelta(days=1)
        age = (ref - dates).dt.days.to_numpy(float)
        w = 0.5 ** (age / self.half_life)

        def unpack(x):
            att, dfn = x[:n] - x[:n].mean(), x[n:2 * n] - x[n:2 * n].mean()
            return att, dfn, x[2 * n], x[2 * n + 1], x[2 * n + 2]

        def nll(x):
            att, dfn, c, gamma, rho = unpack(x)
            mu_h = np.exp(c + gamma + att[h] + dfn[a])
            mu_a = np.exp(c + att[a] + dfn[h])
            ll = (np.log(_tau(hg, ag, mu_h, mu_a, rho)) + poisson.logpmf(hg, mu_h) + poisson.logpmf(ag, mu_a))
            return -(w * ll).sum() + self.ridge * (np.sum(att ** 2) + np.sum(dfn ** 2))

        x0 = np.zeros(2 * n + 3)
        x0[2 * n] = np.log(max(np.mean(np.concatenate([hg, ag])), 0.1))
        x0[2 * n + 1] = 0.2
        bounds = [(None, None)] * (2 * n) + [(None, None), (None, None), RHO_BOUNDS]
        res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
        self.converged = bool(res.success)
        self.att, self.dfn, self.c, self.gamma, self.rho = unpack(res.x)
        self.n_unseen_last_predict = 0
        return self

    # -- prediction
    def _mu(self, df):
        h = df["home"].map(self.idx)
        a = df["away"].map(self.idx)
        self.n_unseen_last_predict = int(h.isna().sum() + a.isna().sum())
        att_h = np.where(h.isna(), 0.0, self.att[h.fillna(0).astype(int)])
        dfn_h = np.where(h.isna(), 0.0, self.dfn[h.fillna(0).astype(int)])
        att_a = np.where(a.isna(), 0.0, self.att[a.fillna(0).astype(int)])
        dfn_a = np.where(a.isna(), 0.0, self.dfn[a.fillna(0).astype(int)])
        return np.exp(self.c + self.gamma + att_h + dfn_a), np.exp(self.c + att_a + dfn_h)

    def predict_mu(self, df):
        return self._mu(df)

    def predict_matrix(self, df) -> np.ndarray:
        mu_h, mu_a = self._mu(df)
        k = np.arange(self.max_goals + 1)
        m = (poisson.pmf(k[None, :, None], mu_h[:, None, None]) * poisson.pmf(k[None, None, :], mu_a[:, None, None]))
        i, j = k[None, :, None], k[None, None, :]
        m = m * _tau(i, j, mu_h[:, None, None], mu_a[:, None, None], self.rho)
        return m / m.sum(axis=(1, 2), keepdims=True)

    def predict_markets(self, df, lines=(1.5, 2.5, 3.5)) -> pd.DataFrame:
        mk = derived_markets(self.predict_matrix(df), lines)
        mu_h, mu_a = self._mu(df)
        mk["mu_home"], mk["mu_away"] = mu_h, mu_a
        mk.index = df.index
        return mk

    def predict_proba(self, df) -> np.ndarray:
        return self.predict_markets(df)[["p_home", "p_draw", "p_away"]].to_numpy()
