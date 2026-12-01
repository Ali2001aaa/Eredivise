"""Chronological split + baseline evaluation. The final-test seasons are locked: asking for them
raises unless unlock_final_test=True is passed explicitly (reserved for the single final evaluation)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import WARMUP_SEASONS
from src.evaluation import metrics as M
from src.models import baselines as B

HELD_OUT_SEASONS = {"2025/26", "2026/27"}   # final historical test + current season
MIN_HISTORY = 5                              # prior finished matches required for BOTH teams


def split_chronological(feats: pd.DataFrame, train_seasons, valid_season, unlock_final_test=False):
    used = set(train_seasons) | {valid_season}
    warm = used & set(WARMUP_SEASONS)
    if warm:
        raise ValueError(f"Seasons {sorted(warm)} are warm-up history (features/Elo only) and cannot be "
                         "used for training or validation.")
    locked = used & HELD_OUT_SEASONS
    if locked and not unlock_final_test:
        raise ValueError(f"Seasons {sorted(locked)} are held out (final test / current season) and cannot "
                         "be used for training or validation.")
    fin = feats[feats["y_result"].notna() & feats["season"].isin(used)]
    ok = (fin["h_n_prior"] >= MIN_HISTORY) & (fin["a_n_prior"] >= MIN_HISTORY)
    train = fin[ok & fin["season"].isin(train_seasons)].copy()
    valid = fin[ok & (fin["season"] == valid_season)].copy()
    if len(train) and len(valid) and not train["date_utc"].max() < valid["date_utc"].min():
        raise ValueError("Training data is not strictly earlier than validation data.")
    excluded = fin[~ok].groupby("season").size().rename("excluded_insufficient_history").to_frame()
    return train, valid, excluded


def evaluate_outcome(train, valid):
    models = [B.LeagueFrequencyOutcome(), B.PoissonOutcome(B.LeagueMeanCount()),
              B.PoissonOutcome(B.RollingMeanCount()), B.PoissonOutcome(B.PoissonRegressionCount()),
              B.LogRegOutcome()]
    rows, probas = [], {}
    for m in models:
        m.fit(train)
        p = m.predict_proba(valid)
        ok = ~np.isnan(p).any(axis=1)
        rep = M.classification_report_1x2(valid.loc[ok, "y_result"].to_numpy(), p[ok])
        rows.append({"model": m.name, **rep, "n_not_predicted": int((~ok).sum())})
        probas[m.name] = p
    return pd.DataFrame(rows), probas


def evaluate_counts(train, valid, targets=None, level=0.8):
    rows = []
    for target in targets or list(B.COUNT_TARGETS):
        yh_c, ya_c = B.y_cols(target)
        v = valid.dropna(subset=[yh_c, ya_c])
        if v.empty:
            continue
        for model in B.all_count_baselines():
            model.fit(train.dropna(subset=[yh_c, ya_c]), target)
            mu_h, mu_a = model.predict_mu(v)
            for side, y, mu in (("home", v[yh_c], mu_h), ("away", v[ya_c], mu_a),
                                ("total", v[yh_c] + v[ya_c], mu_h + mu_a)):
                ok = ~np.isnan(mu)
                if not ok.any():
                    continue
                rows.append({"target": target, "side": side, "model": model.name,
                             **M.count_metrics(y.to_numpy()[ok], mu[ok]),
                             f"coverage_{int(level * 100)}": M.poisson_interval_coverage(y.to_numpy()[ok], mu[ok], level),
                             "n_not_predicted": int((~ok).sum())})
    return pd.DataFrame(rows)


def evaluate_goal_markets(train, valid, lines=(1.5, 2.5, 3.5)):
    """Over/Under and BTTS from Poisson-goal baselines vs the training base rate."""
    tot = valid["y_home_goals"] + valid["y_away_goals"]
    truth = {f"over_{l}": (tot > l).astype(float) for l in lines}
    truth["btts"] = ((valid["y_home_goals"] > 0) & (valid["y_away_goals"] > 0)).astype(float)
    ttot = train["y_home_goals"] + train["y_away_goals"]
    base = {f"over_{l}": float((ttot > l).mean()) for l in lines}
    base["btts"] = float(((train["y_home_goals"] > 0) & (train["y_away_goals"] > 0)).mean())
    rows = []
    for market, y in truth.items():
        rows.append({"market": market, "model": "training_base_rate", "n": len(y),
                     "log_loss": M.binary_log_loss(y, np.full(len(y), base[market])),
                     "brier": M.binary_brier(y, np.full(len(y), base[market]))})
    for cm in (B.LeagueMeanCount(), B.RollingMeanCount(), B.PoissonRegressionCount()):
        cm.fit(train, "goals")
        mu_h, mu_a = cm.predict_mu(valid)
        ok = ~(np.isnan(mu_h) | np.isnan(mu_a))
        mk = B.derived_markets(B.scoreline_matrix(mu_h[ok], mu_a[ok], 15), lines)
        for market, y in truth.items():
            p = mk["p_btts" if market == "btts" else f"p_{market}"].to_numpy()
            rows.append({"market": market, "model": f"poisson_{cm.name}", "n": int(ok.sum()),
                         "log_loss": M.binary_log_loss(y.to_numpy()[ok], p),
                         "brier": M.binary_brier(y.to_numpy()[ok], p)})
    return pd.DataFrame(rows)
