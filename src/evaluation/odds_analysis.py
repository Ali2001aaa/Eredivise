"""Odds / expected-value analysis for research. It never recommends a wager.

P_market = 1/odds (raw, includes the bookmaker margin); the normalised estimate divides by the sum of raw
probabilities. Edge = P_model - P_market(normalised). EV = P_model * odds - 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_COMPARABLE = 100        # comparable historical matches needed before local statistics mean anything (heuristic)
COMPARABLE_WIDTH = 0.05     # +/- 5 percentage points around the model probability (heuristic)
OUTCOMES = ("H", "D", "A")
OUTCOME_RU = {"H": "Победа хозяев", "D": "Ничья", "A": "Победа гостей"}
ODDS_COL = {"H": "odds_h", "D": "odds_d", "A": "odds_a"}


def implied(odds: dict) -> dict:
    if any(odds[k] <= 1.0 for k in OUTCOMES):
        raise ValueError("Decimal odds must be greater than 1.00.")
    raw = {k: 1.0 / odds[k] for k in OUTCOMES}
    total = sum(raw.values())
    return {"raw": raw, "overround": total - 1.0, "normalized": {k: raw[k] / total for k in OUTCOMES}}


def edge_ev_table(p_model: dict, odds: dict) -> pd.DataFrame:
    imp = implied(odds)
    rows = []
    for k in OUTCOMES:
        rows.append({"outcome": k, "Исход": OUTCOME_RU[k], "odds": odds[k], "p_raw": imp["raw"][k], "p_market": imp["normalized"][k],
                     "p_model": p_model[k], "edge_pp": (p_model[k] - imp["normalized"][k]) * 100.0, "ev": p_model[k] * odds[k] - 1.0})
    return pd.DataFrame(rows)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def comparable_history(hist_outcome: pd.DataFrame, feats: pd.DataFrame, odds_hist: pd.DataFrame | None, outcome: str,
                       p_model: float, width: float = COMPARABLE_WIDTH, model: str = "logreg") -> dict:
    """Out-of-sample matches where the model gave this outcome a probability within +/- width of p_model."""
    o = hist_outcome[hist_outcome["model"] == model].merge(feats[["match_id", "y_result"]], on="match_id")
    o = o[o["y_result"].notna()]
    sel = o[(o[f"p_{outcome}"] - p_model).abs() <= width].copy()
    n = len(sel)
    hits = int((sel["y_result"] == outcome).sum())
    out = {"n": n, "hits": hits, "observed": hits / n if n else float("nan"), "ci": wilson(hits, n),
           "mean_predicted": float(sel[f"p_{outcome}"].mean()) if n else float("nan"),
           "n_odds": 0, "roi": float("nan"), "roi_ci": (float("nan"), float("nan"))}
    if odds_hist is not None and len(odds_hist) and n:
        j = sel.merge(odds_hist[["match_id", ODDS_COL[outcome]]], on="match_id").dropna(subset=[ODDS_COL[outcome]])
        if len(j) >= 2:
            ret = (j["y_result"] == outcome).astype(float) * j[ODDS_COL[outcome]] - 1.0
            se = ret.std(ddof=1) / np.sqrt(len(ret))
            out.update(n_odds=int(len(ret)), roi=float(ret.mean()), roi_ci=(float(ret.mean() - 1.96 * se), float(ret.mean() + 1.96 * se)))
    return out


def assess_basis(local: dict, p_model: float, overall_status: str, vs_bookmakers: str, min_n: int = MIN_COMPARABLE) -> dict:
    """Reasons why a model-vs-market gap should NOT be read as an advantage. Never returns a recommendation."""
    reasons = []
    if local["n"] < min_n:
        reasons.append(f"Мало сопоставимых матчей в истории ({local['n']} < {min_n}): локальная статистика ненадёжна.")
    elif not (local["ci"][0] <= p_model <= local["ci"][1]):
        reasons.append(f"Калибровка в этом диапазоне плохая: модель даёт около {local['mean_predicted']:.0%}, а в истории событие "
                       f"происходило в {local['observed']:.0%} матчей (95% ДИ {local['ci'][0]:.0%}–{local['ci'][1]:.0%}).")
    if overall_status == "insufficient":
        reasons.append("Для этого матча надёжность прогноза недостаточна (см. страницу «Match Prediction»).")
    if vs_bookmakers == "none":
        reasons.append("На проверочном сезоне модель не показала преимущества над коэффициентами букмекеров.")
    if local["n_odds"] >= 30 and not local["roi_ci"][0] > 0:
        reasons.append("Исторический доход по сопоставимым матчам статистически не отличается от нуля или отрицателен.")
    verdict = ("Нет оснований считать расхождение с рынком преимуществом." if reasons else
               "Критерии выше не нашли явных возражений, но это не доказательство преимущества: прошлые результаты не гарантируют будущих.")
    return {"reasons": reasons, "verdict": verdict}
