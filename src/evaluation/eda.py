"""Exploratory summaries over FINISHED matches (descriptive only, no modelling)."""
from __future__ import annotations

import pandas as pd

COUNTS = ["goals", "shots", "shots_on_target", "corners", "fouls", "yellow_cards", "red_cards"]


def _col(side, c):
    return f"home_{c}" if side == "home" else f"away_{c}"


def season_summary(wide: pd.DataFrame) -> pd.DataFrame:
    f = wide[wide.match_status == "FINISHED"].copy()
    f["total_goals"] = f.home_goals + f.away_goals
    rows = []
    for season, g in f.groupby("season"):
        r = {"season": season, "n": len(g),
             "home_win_%": round(100 * (g.home_goals > g.away_goals).mean(), 1),
             "draw_%": round(100 * (g.home_goals == g.away_goals).mean(), 1),
             "away_win_%": round(100 * (g.home_goals < g.away_goals).mean(), 1),
             "goals/match": round(g.total_goals.mean(), 2),
             "over_2.5_%": round(100 * (g.total_goals > 2.5).mean(), 1),
             "btts_%": round(100 * ((g.home_goals > 0) & (g.away_goals > 0)).mean(), 1)}
        for c in COUNTS[1:]:
            r[f"{c}/match"] = round((g[_col("home", c)] + g[_col("away", c)]).mean(), 2)
        rows.append(r)
    return pd.DataFrame(rows)


def dispersion_table(wide: pd.DataFrame) -> pd.DataFrame:
    """Variance/mean per team-match count (=1 for Poisson; >1 suggests Negative Binomial) + home/away correlation."""
    f = wide[wide.match_status == "FINISHED"]
    rows = []
    for c in COUNTS:
        h, a = f[_col("home", c)], f[_col("away", c)]
        pooled = pd.concat([h, a]).dropna()
        both = pd.concat([h, a], axis=1).dropna()
        rows.append({"count": c, "n_team_matches": len(pooled), "mean": round(pooled.mean(), 3),
                     "var/mean": round(pooled.var() / pooled.mean(), 3) if pooled.mean() > 0 else None,
                     "home_mean": round(h.mean(), 3), "away_mean": round(a.mean(), 3),
                     "corr_home_away": round(both.iloc[:, 0].corr(both.iloc[:, 1]), 3) if len(both) > 2 else None})
    return pd.DataFrame(rows)


def feature_missingness(feats: pd.DataFrame, cols) -> pd.DataFrame:
    n = feats[cols].isna().sum()
    return n[n > 0].rename("missing").to_frame().assign(pct=lambda d: (100 * d.missing / len(feats)).round(1))
