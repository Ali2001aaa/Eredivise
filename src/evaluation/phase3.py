"""Phase 3 orchestration: walk-forward comparison of advanced models, calibration, market benchmark.
Everything here uses only validation seasons; held-out seasons are locked in walk_forward/backtesting."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.odds import implied_probabilities
from src.evaluation import metrics as M
from src.evaluation.walk_forward import walk_forward
from src.models import baselines as B
from src.models import counts_advanced as C
from src.models.calibration import MulticlassCalibrator
from src.models.dixon_coles import DixonColes

PROB_COLS = ["p_H", "p_D", "p_A"]


def _proba_df(p):
    return pd.DataFrame(np.asarray(p, float), columns=PROB_COLS)


# ------------------------------------------------------------------ outcome
def outcome_fit_predicts(wide_cols, include_catboost=False) -> dict:
    fns = {
        "league_frequency": lambda tr, bl: _proba_df(B.LeagueFrequencyOutcome().fit(tr).predict_proba(bl)),
        "logreg": lambda tr, bl: _proba_df(B.LogRegOutcome().fit(tr).predict_proba(bl)),
        "poisson_glm": lambda tr, bl: _proba_df(B.PoissonOutcome(B.PoissonRegressionCount()).fit(tr).predict_proba(bl)),
        "dixon_coles": lambda tr, bl: _proba_df(DixonColes().fit(tr, ref_date=bl["date_utc"].min()).predict_proba(bl)),
        "hgb": lambda tr, bl: _proba_df(C.GBOutcome("hgb", C.hgb_classifier_factory(), wide_cols).fit(tr).predict_proba(bl)),
    }
    if include_catboost:
        fac = C.catboost_classifier_factory()
        fns["catboost"] = lambda tr, bl: _proba_df(C.GBOutcome("catboost", fac, wide_cols).fit(tr).predict_proba(bl))
    return fns


def add_blend(oof: dict, names, label="blend_equal") -> dict:
    names = [n for n in names if n in oof and len(oof[n])]
    if len(names) >= 2:
        common = oof[names[0]].index
        for n in names[1:]:
            common = common.intersection(oof[n].index)
        oof[label] = sum(oof[n].loc[common, PROB_COLS] for n in names) / len(names)
    return oof


def summarize_outcome(oof: dict, feats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, p in oof.items():
        if p.empty:
            continue
        ok = p[PROB_COLS].notna().all(axis=1)
        p = p[ok]
        y = feats.loc[p.index, "y_result"]
        rows.append({"model": name, "season": "ALL", **M.classification_report_1x2(y.to_numpy(), p[PROB_COLS].to_numpy())})
        for s, idx in feats.loc[p.index].groupby("season").groups.items():
            rows.append({"model": name, "season": s,
                         **M.classification_report_1x2(feats.loc[idx, "y_result"].to_numpy(), p.loc[idx, PROB_COLS].to_numpy())})
    return pd.DataFrame(rows)


def bootstrap_vs_references(oof: dict, feats: pd.DataFrame, refs=("league_frequency", "logreg")) -> pd.DataFrame:
    rows = []
    for ref in refs:
        if ref not in oof or oof[ref].empty:
            continue
        for name, p in oof.items():
            if name == ref or p.empty:
                continue
            idx = p.index.intersection(oof[ref].index)
            y = feats.loc[idx, "y_result"].to_numpy()
            la = M.per_match_log_loss(y, p.loc[idx, PROB_COLS].to_numpy())
            lb = M.per_match_log_loss(y, oof[ref].loc[idx, PROB_COLS].to_numpy())
            rows.append({"model": name, "vs": ref, **M.paired_bootstrap(la, lb)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ goal markets
def _market_df(mk: pd.DataFrame, lines) -> pd.DataFrame:
    out = pd.DataFrame({"btts": mk["p_btts"].to_numpy()})
    for l in lines:
        out[f"over_{l}"] = mk[f"p_over_{l}"].to_numpy()
    return out


def market_fit_predicts(lines=(1.5, 2.5, 3.5)) -> dict:
    def base(tr, bl):
        tot = tr["y_home_goals"] + tr["y_away_goals"]
        out = pd.DataFrame({f"over_{l}": float((tot > l).mean()) for l in lines}, index=range(len(bl)))
        out["btts"] = float(((tr["y_home_goals"] > 0) & (tr["y_away_goals"] > 0)).mean())
        return out

    def glm(tr, bl):
        cm = B.PoissonRegressionCount().fit(tr, "goals")
        mu_h, mu_a = cm.predict_mu(bl)
        return _market_df(B.derived_markets(B.scoreline_matrix(mu_h, mu_a, 15), lines), lines)

    def dc(tr, bl):
        return _market_df(DixonColes().fit(tr, ref_date=bl["date_utc"].min()).predict_markets(bl, lines), lines)

    return {"base_rate": base, "poisson_glm": glm, "dixon_coles": dc}


def summarize_markets(preds: dict, feats: pd.DataFrame, lines=(1.5, 2.5, 3.5)) -> pd.DataFrame:
    rows = []
    for name, p in preds.items():
        if p.empty:
            continue
        f = feats.loc[p.index]
        tot = f["y_home_goals"] + f["y_away_goals"]
        truth = {f"over_{l}": (tot > l).astype(float) for l in lines}
        truth["btts"] = ((f["y_home_goals"] > 0) & (f["y_away_goals"] > 0)).astype(float)
        for market, y in truth.items():
            rows.append({"market": market, "model": name, "n": len(y),
                         "log_loss": M.binary_log_loss(y, p[market]), "brier": M.binary_brier(y, p[market])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ counts
def count_specs(wide_cols, include_catboost=False) -> dict:
    specs = {
        "league_mean_poisson": lambda: C.CountModel("league_mean_poisson", C.constant_factory(), "poisson", "const"),
        "glm_poisson": lambda: C.CountModel("glm_poisson", C.poisson_glm_factory(), "poisson", "glm"),
        "glm_nb": lambda: C.CountModel("glm_nb", C.poisson_glm_factory(), "nb", "glm"),
        "hgb_nb": lambda: C.CountModel("hgb_nb", C.hgb_poisson_factory(), "nb", "wide", wide_cols),
    }
    if include_catboost:
        fac = C.catboost_poisson_factory()
        specs["catboost_nb"] = lambda: C.CountModel("catboost_nb", fac, "nb", "wide", wide_cols)
    return specs


def count_predictions(feats, eval_seasons, make, target, step_days=56, min_train=200, unlock_final_test=False):
    """Walk-forward means and dispersions for one count target: columns mu_/alpha_ x home/away/total."""
    def fp(train, block):
        m = make().fit(train, target)
        mu = m.predict(block)
        out = pd.DataFrame({f"mu_{s}": mu[s] for s in ("home", "away", "total")})
        for s in ("home", "away", "total"):
            out[f"alpha_{s}"] = m.alpha[s]
        return out
    return walk_forward(feats, eval_seasons, {"m": fp}, step_days, min_train, unlock_final_test)["m"]


def evaluate_counts_walk_forward(feats, eval_seasons, specs: dict, targets, step_days=56, level=0.8,
                                 skip_flexible_for=("red_cards",), min_train=200) -> pd.DataFrame:
    rows = []
    for target in targets:
        yh, ya = B.y_cols(target)
        for name, make in specs.items():
            if target in skip_flexible_for and name.startswith(("hgb", "catboost")):
                continue
            kind = make().dist
            preds = count_predictions(feats, eval_seasons, make, target, step_days, min_train)
            if preds.empty:
                continue
            f = feats.loc[preds.index]
            ys = {"home": f[yh], "away": f[ya], "total": f[yh] + f[ya]}
            for side in ("home", "away", "total"):
                ok = (preds[f"mu_{side}"].notna() & ys[side].notna()).to_numpy()
                rows.append({"target": target, "side": side, "model": name, "dist": kind,
                             "alpha": float(preds[f"alpha_{side}"].mean()),
                             **M.count_metrics_dist(ys[side].to_numpy()[ok], preds[f"mu_{side}"].to_numpy()[ok],
                                                    preds[f"alpha_{side}"].to_numpy()[ok], kind, level)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ calibration
def calibration_experiment(proba: pd.DataFrame, y: pd.Series, seasons: pd.Series, fit_season, test_season,
                           methods=("none", "temperature", "platt", "isotonic")):
    fit = (seasons == fit_season).to_numpy()
    test = (seasons == test_season).to_numpy()
    rows, calibrated = [], {}
    for method in methods:
        cal = MulticlassCalibrator(method).fit(proba.to_numpy()[fit], y.to_numpy()[fit])
        pt = cal.transform(proba.to_numpy()[test])
        calibrated[method] = pt
        rows.append({"method": method, "fit_season": fit_season, "test_season": test_season, "n_fit": int(fit.sum()),
                     "n_test": int(test.sum()), "log_loss": M.log_loss_multiclass(y.to_numpy()[test], pt),
                     "brier": M.brier_multiclass(y.to_numpy()[test], pt),
                     **({"temperature": cal.T} if method == "temperature" else {})})
    return pd.DataFrame(rows), calibrated


# ------------------------------------------------------------------ market benchmark
def evaluate_vs_market(oof: dict, feats: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    if odds is None or odds.empty:
        return pd.DataFrame()
    o = odds.dropna(subset=["odds_h", "odds_d", "odds_a"]).drop_duplicates("match_id").set_index("match_id")
    rows = []
    for name, p in oof.items():
        if p.empty:
            continue
        f = feats.loc[p.index]
        have = f["match_id"].isin(o.index).to_numpy()
        if have.sum() < 30:
            continue
        sub, ps = f[have], p[have]
        od = o.loc[sub["match_id"]]
        mk, over = implied_probabilities(od["odds_h"].to_numpy(), od["odds_d"].to_numpy(), od["odds_a"].to_numpy())
        y = sub["y_result"].to_numpy()
        lm = M.per_match_log_loss(y, mk)
        lp = M.per_match_log_loss(y, ps[PROB_COLS].to_numpy())
        rows.append({"model": name, "n": int(have.sum()), "model_log_loss": float(lp.mean()),
                     "market_log_loss": float(lm.mean()), "avg_overround": float(over.mean()),
                     **{k: v for k, v in M.paired_bootstrap(lp, lm).items() if k != "n"}})
    return pd.DataFrame(rows)
