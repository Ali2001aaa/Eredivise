"""Transparent uncertainty assessment. Each indicator states its value, status and why it matters.
Thresholds marked (heuristic) are judgement calls, not fitted quantities."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.backtesting import MIN_HISTORY

INSUFFICIENT_MSG = "Insufficient confidence — prediction should not be relied upon."
STAT_COLS = ["home_shots", "away_shots", "home_corners", "away_corners", "home_fouls", "away_fouls"]


def _team_completeness(wide: pd.DataFrame, team: str, n: int = 10) -> tuple[float, int]:
    t = wide[(wide.match_status == "FINISHED") & ((wide.home == team) | (wide.away == team))].sort_values("date_utc").tail(n)
    if t.empty:
        return 0.0, 0
    return float(t[STAT_COLS].notna().all(axis=1).mean()), len(t)


def league_drift(wide: pd.DataFrame, meta: dict, recent: int = 60):
    """z-score of recent mean total goals vs the training-window mean (heuristic shift detector)."""
    fin = wide[wide.match_status == "FINISHED"].sort_values("date_utc")
    td = meta.get("train_data", {})
    train = fin[(fin.date_utc.str[:10] >= td.get("first_date", "0000")) & (fin.date_utc.str[:10] <= td.get("last_date", "9999"))]
    if len(train) < 100 or len(fin) < recent:
        return None
    g = (train.home_goals + train.away_goals).astype(float)
    r = (fin.tail(recent).home_goals + fin.tail(recent).away_goals).astype(float)
    se = g.std(ddof=1) / np.sqrt(len(r))
    return {"train_mean": float(g.mean()), "recent_mean": float(r.mean()), "z": float((r.mean() - g.mean()) / se)}


def assess_uncertainty(fx: pd.DataFrame, p_primary, p_secondary, wide: pd.DataFrame, meta: dict,
                       outcome_label: str = "supported") -> dict:
    row = fx.iloc[0]
    ind = []

    def add(key, name, value, status, why, detail=None):
        ind.append({"key": key, "indicator": name, "value": value, "status": status, "why": why, "detail": detail or {}})

    n = int(min(row["h_n_prior"], row["a_n_prior"]))
    add("history", "Team history (matches in data)", f"home {int(row['h_n_prior'])} / away {int(row['a_n_prior'])}",
        "bad" if n < MIN_HISTORY else "warn" if n < 20 else "ok",
        f"Form averages and Elo are unreliable with fewer than {MIN_HISTORY} prior matches (new/promoted teams); "
        "under 20 they lean heavily on the league-average prior. (thresholds: heuristic)")

    d = float(np.max(np.abs(np.asarray(p_primary) - np.asarray(p_secondary))))
    add("disagreement", "Model disagreement (logreg vs Dixon-Coles)", f"max |Δp| = {d:.3f}",
        "bad" if d >= 0.12 else "warn" if d >= 0.07 else "ok",
        "Two independently built models should roughly agree; a large gap signals an unstable estimate. (thresholds: heuristic)",
        {"max_diff": d})

    ch, nh = _team_completeness(wide, row["home"])
    ca, na = _team_completeness(wide, row["away"])
    worst = min(ch, ca)
    add("completeness", "Recent statistics completeness (last 10 matches)", f"home {ch:.0%} / away {ca:.0%}",
        "warn" if worst < 0.8 else "ok",
        "Shots, corners and fouls must be present for both teams in recent matches. Referee, lineups and xG are never "
        "available for historical matches in this dataset.", {"home": ch, "away": ca})

    dr = league_drift(wide, meta)
    if dr is None:
        add("drift", "League scoring drift", "n/a", "warn", "Not enough data to compare recent scoring with the training window.")
    else:
        add("drift", "League scoring drift", f"recent {dr['recent_mean']:.2f} vs train {dr['train_mean']:.2f} goals/match (z={dr['z']:+.1f})",
            "warn" if abs(dr["z"]) > 2 else "ok",
            "A distribution shift between the training window and recent matches (e.g. more goals) can bias every forecast. (|z|>2: heuristic)",
            dr)

    since = wide[(wide.match_status == "FINISHED") & (wide.date_utc.str[:10] > meta.get("train_data", {}).get("last_date", "9999"))]
    add("stale", "Matches played since model training", str(len(since)), "warn" if len(since) > 30 else "ok",
        "The production model does not know about matches played after its training date; retrain when this grows. (>30: heuristic)",
        {"n": int(len(since))})

    add("reliability", "Validated skill for 1X2 (final test 2025/26)", outcome_label,
        "ok" if outcome_label == "supported" else "warn",
        "Based on the pre-declared one-shot test. Even a supported model has NOT been shown to beat bookmaker closing odds.",
        {"label": outcome_label})

    bad = {i["key"] for i in ind if i["status"] == "bad"}
    overall = "insufficient" if bad & {"history", "disagreement"} else "warn" if any(i["status"] in ("warn", "bad") for i in ind) else "ok"
    return {"overall": overall, "message": INSUFFICIENT_MSG if overall == "insufficient" else "", "indicators": ind}
