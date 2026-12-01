"""Pre-match prediction for a future fixture from the production bundle."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings

RELIABILITY_PATH = settings.ROOT / "config" / "reliability.json"
LEVEL = (0.1, 0.9)  # central 80% interval
DEFAULT_LINES = {"shots": (22.5, 26.5, 30.5), "shots_on_target": (7.5, 9.5, 11.5), "corners": (8.5, 9.5, 10.5, 11.5),
                 "fouls": (18.5, 20.5, 22.5), "yellow_cards": (2.5, 3.5, 4.5), "red_cards": (0.5,), "goals": (1.5, 2.5, 3.5)}


class PredictionUnavailable(RuntimeError):
    pass


def load_reliability(path=RELIABILITY_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def predict_fixture(bundle: dict, fx: pd.DataFrame, reliability: dict, lines: dict | None = None) -> dict:
    lines = lines or DEFAULT_LINES
    p_lr = np.asarray(bundle["logreg"].predict_proba(fx))[0]
    if np.isnan(p_lr).any():
        raise PredictionUnavailable("Features are incomplete for this fixture (a team has no usable history).")
    dc = bundle["dixon_coles"]
    mk = dc.predict_markets(fx).iloc[0]
    matrix = dc.predict_matrix(fx)[0]
    top = sorted(((i, j, float(matrix[i, j])) for i in range(matrix.shape[0]) for j in range(matrix.shape[1])),
                 key=lambda t: -t[2])[:8]
    out = {
        "outcome": {"primary": dict(zip("HDA", map(float, p_lr))),
                    "dixon_coles": {"H": float(mk.p_home), "D": float(mk.p_draw), "A": float(mk.p_away)},
                    "reliability": reliability["outcome_1x2"]},
        "scorelines": pd.DataFrame(top, columns=["home_goals", "away_goals", "probability"]),
        "score_matrix": matrix[:7, :7],
        "dc_expected_goals": {"home": float(mk.mu_home), "away": float(mk.mu_away)},
        "goal_markets": {f"over_{l}": {"p": float(mk[f"p_over_{l}"]), "reliability": reliability["goal_markets"][f"over_{l}"]}
                         for l in (1.5, 2.5, 3.5)},
        "counts": {},
    }
    out["goal_markets"]["btts"] = {"p": float(mk.p_btts), "reliability": reliability["goal_markets"]["btts"]}
    for target, model in bundle["counts"].items():
        mu = model.predict(fx)
        entry = {}
        for side in ("home", "away", "total"):
            m = float(mu[side][0])
            if np.isnan(m):
                continue
            entry[side] = {"mu": m, "lo": model.ppf(side, LEVEL[0], m), "hi": model.ppf(side, LEVEL[1], m),
                           "reliability": reliability[target][side], "model": model.name}
        if "total" in entry:
            entry["total"]["over"] = {l: model.prob_over("total", l, entry["total"]["mu"]) for l in lines.get(target, ())}
        out["counts"][target] = entry
    return out
