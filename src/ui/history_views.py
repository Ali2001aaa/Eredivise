"""Pure helpers for the Historical Analysis page (no Streamlit). Inputs are the out-of-sample history frames
(src.evaluation.history) and the features table (for actual results)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

from src.evaluation import metrics as M
from src.models.baselines import y_cols

PERIOD_RU = {"validation_walk_forward": "проверка (модель переобучалась перед каждым блоком матчей)",
             "final_test_frozen": "финальный тест (прогнозы заморожены до просмотра результатов)",
             "live_monitoring": "текущий сезон (мониторинг)"}
MARKETS = {"over_1.5": "Тотал больше 1.5", "over_2.5": "Тотал больше 2.5", "over_3.5": "Тотал больше 3.5", "btts": "Обе забьют"}
_IDX = {"H": 0, "D": 1, "A": 2}


def _meta(feats: pd.DataFrame) -> pd.DataFrame:
    cols = ["match_id", "date_utc", "season", "home", "away"] + [c for c in feats.columns if c.startswith("y_")]
    return feats[cols]


def _filter(df: pd.DataFrame, season=None, team=None) -> pd.DataFrame:
    if season:
        df = df[df["season"] == season]
    if team:
        df = df[(df["home"] == team) | (df["away"] == team)]
    return df.sort_values("date_utc")


def seasons_available(hist: dict, feats: pd.DataFrame) -> list[str]:
    ids = set(hist["outcome"]["match_id"])
    return sorted(feats.loc[feats["match_id"].isin(ids), "season"].unique())


def teams_available(hist: dict, feats: pd.DataFrame, season=None) -> list[str]:
    f = feats[feats["match_id"].isin(set(hist["outcome"]["match_id"]))]
    if season:
        f = f[f["season"] == season]
    return sorted(set(f["home"]) | set(f["away"]))


# ------------------------------------------------------------------ 1X2
def outcome_table(hist, feats, season=None, team=None, model="logreg") -> pd.DataFrame:
    o = hist["outcome"]
    t = o[o["model"] == model].drop(columns=["model"]).merge(_meta(feats), on="match_id")
    base = o[o["model"] == "league_frequency"][["match_id", "p_H", "p_D", "p_A"]]
    t = t.merge(base.rename(columns={"p_H": "b_H", "p_D": "b_D", "p_A": "b_A"}), on="match_id", how="left")
    t = t[t["y_result"].notna()].copy()
    if t.empty:
        return t
    idx = t["y_result"].map(_IDX).to_numpy()
    rows = np.arange(len(t))
    t["actual"] = t["y_result"]
    t["p_actual"] = t[["p_H", "p_D", "p_A"]].to_numpy()[rows, idx]
    t["p_actual_base"] = t[["b_H", "b_D", "b_A"]].to_numpy()[rows, idx]
    t["predicted"] = np.array(["H", "D", "A"])[t[["p_H", "p_D", "p_A"]].to_numpy().argmax(axis=1)]
    t["correct"] = t["predicted"] == t["actual"]
    t["score"] = t["y_home_goals"].astype(int).astype(str) + ":" + t["y_away_goals"].astype(int).astype(str)
    return _filter(t, season, team).reset_index(drop=True)


def outcome_summary(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    out = {"n": int(len(t)), "accuracy": float(t["correct"].mean()), "log_loss": float(-np.log(np.clip(t["p_actual"], 1e-12, 1)).mean()),
           "avg_p_actual": float(t["p_actual"].mean())}
    if t["p_actual_base"].notna().all():
        out["base_log_loss"] = float(-np.log(np.clip(t["p_actual_base"], 1e-12, 1)).mean())
    return out


def rolling_outcome(t: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """Rolling mean log loss of the model and of the league-frequency baseline, in match order."""
    if len(t) < 10 or not t["p_actual_base"].notna().all():
        return pd.DataFrame()
    w = min(window, max(len(t) // 2, 5))
    d = pd.DataFrame({"date": t["date_utc"].str[:10],
                      "Модель": (-np.log(np.clip(t["p_actual"], 1e-12, 1))).rolling(w).mean(),
                      "Простые частоты лиги": (-np.log(np.clip(t["p_actual_base"], 1e-12, 1))).rolling(w).mean()})
    return d.dropna().reset_index(drop=True)


def calibration_points(t: pd.DataFrame, outcome: str = "H", n_bins: int = 5) -> pd.DataFrame:
    if len(t) < 10:
        return pd.DataFrame()
    return M.calibration_table((t["actual"] == outcome).astype(float).to_numpy(), t[f"p_{outcome}"].to_numpy(), n_bins)


# ------------------------------------------------------------------ counts
def interval(mu, alpha, kind: str, level: float = 0.8):
    mu = np.clip(np.asarray(mu, float), 1e-9, None)
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    if kind == "nb":
        n = 1.0 / np.clip(np.asarray(alpha, float), 1e-6, None)
        p = n / (n + mu)
        return nbinom.ppf(lo_q, n, p), nbinom.ppf(hi_q, n, p)
    return poisson.ppf(lo_q, mu), poisson.ppf(hi_q, mu)


def counts_table(hist, feats, target: str, side: str, season=None, team=None) -> pd.DataFrame:
    c = hist["counts"]
    c = c[c["target"] == target].merge(_meta(feats), on="match_id")
    if c.empty:
        return c
    yh, ya = y_cols(target)
    actual = {"home": c[yh], "away": c[ya], "total": c[yh] + c[ya]}[side]
    c = c.assign(actual=actual, predicted=c[f"mu_{side}"])
    c = c[c["actual"].notna() & c["predicted"].notna()].copy()
    lo, hi = interval(c["predicted"], c[f"alpha_{side}"], c["dist"].iloc[0])
    c["lo"], c["hi"] = lo, hi
    c["error"] = c["actual"] - c["predicted"]
    c["inside"] = (c["actual"] >= c["lo"]) & (c["actual"] <= c["hi"])
    return _filter(c, season, team).reset_index(drop=True)


def counts_summary(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    return {"n": int(len(t)), "mae": float(t["error"].abs().mean()), "bias": float((t["predicted"] - t["actual"]).mean()),
            "coverage": float(t["inside"].mean()), "mean_actual": float(t["actual"].mean())}


def monthly_error(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return pd.DataFrame()
    d = t.assign(month=t["date_utc"].str[:7])
    g = d.groupby("month").agg(n=("error", "size"), mae=("error", lambda s: s.abs().mean()),
                               bias=("predicted", "mean"), actual=("actual", "mean")).reset_index()
    g["bias"] = g["bias"] - g["actual"]
    return g.drop(columns="actual")


def actual_distribution(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return pd.DataFrame()
    return t["actual"].astype(int).value_counts().sort_index().rename_axis("value").reset_index(name="count")


# ------------------------------------------------------------------ goal markets
def markets_table(hist, feats, market: str, season=None, team=None) -> pd.DataFrame:
    m = hist["markets"]
    if m.empty:
        return m
    main = m[m["model"] == "dixon_coles"][["match_id", market]].rename(columns={market: "p"})
    base = m[m["model"] == "base_rate"][["match_id", market]].rename(columns={market: "p_base"})
    t = main.merge(base, on="match_id", how="left").merge(_meta(feats), on="match_id")
    t = t[t["y_home_goals"].notna()].copy()
    tot = t["y_home_goals"] + t["y_away_goals"]
    t["actual"] = ((t["y_home_goals"] > 0) & (t["y_away_goals"] > 0)).astype(float) if market == "btts" else (tot > float(market.split("_")[1])).astype(float)
    t["score"] = t["y_home_goals"].astype(int).astype(str) + ":" + t["y_away_goals"].astype(int).astype(str)
    return _filter(t, season, team).reset_index(drop=True)


def markets_summary(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    out = {"n": int(len(t)), "observed": float(t["actual"].mean()), "mean_predicted": float(t["p"].mean()),
           "log_loss": M.binary_log_loss(t["actual"], t["p"])}
    if t["p_base"].notna().all():
        out["base_log_loss"] = M.binary_log_loss(t["actual"], t["p_base"])
    return out
