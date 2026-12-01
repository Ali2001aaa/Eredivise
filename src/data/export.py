"""Tabular exports for download."""
from __future__ import annotations

import pandas as pd

COLS = ["date_utc", "season", "home", "away", "home_goals", "away_goals", "match_status", "home_shots", "away_shots",
        "home_shots_on_target", "away_shots_on_target", "home_corners", "away_corners", "home_fouls", "away_fouls",
        "home_yellow_cards", "away_yellow_cards", "home_red_cards", "away_red_cards", "home_expected_goals", "away_expected_goals",
        "source", "collected_at_utc", "match_id"]


def export_matches(wide: pd.DataFrame, season: str | None = None) -> pd.DataFrame:
    w = wide if season is None else wide[wide["season"] == season]
    return w[[c for c in COLS if c in w.columns]].sort_values("date_utc").reset_index(drop=True)


def export_quality_log(conn, limit: int = 100000) -> pd.DataFrame:
    return pd.read_sql("SELECT run_id, stage, check_name, severity, season, match_id, detail, created_at_utc "
                       "FROM data_quality_log ORDER BY log_id DESC LIMIT ?", conn, params=(limit,))
