"""Data-quality checks on the loaded database. Findings go to data_quality_log; nothing is deleted or fixed."""
from __future__ import annotations

import pandas as pd

from config import settings
from src.data import database as db

STAT_COLS = ["shots", "shots_on_target", "corners", "fouls", "yellow_cards", "red_cards"]
# Soft plausibility ceilings per TEAM per match: flag for review, never auto-correct.
SUSPICIOUS = {"shots": 45, "shots_on_target": 25, "corners": 22, "fouls": 35,
              "yellow_cards": 8, "red_cards": 3}


def load_wide(conn) -> pd.DataFrame:
    m = pd.read_sql("""SELECT m.*, th.team_name_normalized AS home, ta.team_name_normalized AS away
                       FROM matches m JOIN teams th ON th.team_id=m.home_team_id
                       JOIN teams ta ON ta.team_id=m.away_team_id""", conn)
    s = pd.read_sql("SELECT * FROM match_statistics", conn)
    for side, flag in (("home", 1), ("away", 0)):
        part = s[s.is_home == flag].drop(columns=["team_id", "is_home", "source", "last_updated"])
        part = part.rename(columns={c: f"{side}_{c}" for c in part.columns if c != "match_id"})
        m = m.merge(part, on="match_id", how="left")
    return m


def coverage_report(conn) -> pd.DataFrame:
    """Per season: matches, finished, and % of FINISHED matches with BOTH teams' stat present."""
    w = load_wide(conn)
    if w.empty:
        return pd.DataFrame()
    fin = w[w.match_status == "FINISHED"]
    rows = []
    for season, g in w.groupby("season"):
        f = fin[fin.season == season]
        r = {"season": season, "matches": len(g), "finished": len(f),
             "teams": len(set(g.home) | set(g.away)),
             "sources": ",".join(sorted(g.source.unique()))}
        for c in STAT_COLS + ["expected_goals", "possession"]:
            r[f"{c}_%"] = round(100 * (f[f"home_{c}"].notna() & f[f"away_{c}"].notna()).mean(), 1) if len(f) else None
        r["referee_%"] = round(100 * f.referee_id.notna().mean(), 1) if len(f) else None
        r["kickoff_time_%"] = round(100 * (g.kickoff_time_known == 1).mean(), 1)
        rows.append(r)
    return pd.DataFrame(rows).sort_values("season").reset_index(drop=True)


def missing_by_column(conn) -> pd.DataFrame:
    w = load_wide(conn)
    return (w.isna().sum().rename("missing").to_frame().assign(pct=lambda d: (100 * d.missing / max(len(w), 1)).round(1))
            .query("missing > 0").sort_values("missing", ascending=False))


def run_validation(conn, run_id: str | None = None) -> pd.DataFrame:
    run_id = run_id or db.utc_now_iso()
    w = load_wide(conn)
    found: list[tuple] = []  # (check, severity, detail, season, match_id)

    def add(check, sev, detail, season=None, match_id=None):
        found.append((check, sev, detail, season, match_id))

    if w.empty:
        add("no_data", "error", "matches table is empty")
    else:
        current = settings.CURRENT_SEASON
        # 1 duplicates across the DB (same calendar day + teams)
        w["day"] = w.date_utc.str[:10]
        for _, g in w[w.duplicated(["day", "home", "away"], keep=False)].groupby(["day", "home", "away"]):
            add("duplicate_match", "error", f"{len(g)} records for {g.home.iloc[0]} v {g.away.iloc[0]} on {g.day.iloc[0]}",
                g.season.iloc[0], g.match_id.iloc[0])
        # 2 team sanity
        for _, r in w[w.home == w.away].iterrows():
            add("team_plays_itself", "error", f"{r.home} listed as home and away", r.season, r.match_id)
        long = pd.concat([w[["match_id", "season", "day", "home"]].rename(columns={"home": "team"}),
                          w[["match_id", "season", "day", "away"]].rename(columns={"away": "team"})])
        for (day, team), g in long.groupby(["day", "team"]):
            if len(g) > 1:
                add("team_twice_same_day", "error", f"{team} has {len(g)} matches on {day}", g.season.iloc[0], g.match_id.iloc[0])
        # 3 date window
        for season, g in w.groupby("season"):
            lo, hi = settings.season_window(season)
            for _, r in g[(g.day < lo) | (g.day > hi)].iterrows():
                add("date_outside_season_window", "warning", f"{r.day} outside {lo}..{hi}", season, r.match_id)
        # 4 results consistency
        fin = w.match_status == "FINISHED"
        for _, r in w[fin & (w.home_goals.isna() | w.away_goals.isna())].iterrows():
            add("finished_without_score", "error", "FINISHED but a goal count is NULL", r.season, r.match_id)
        for _, r in w[~fin & (w.home_goals.notna() | w.away_goals.notna())].iterrows():
            add("scheduled_with_score", "error", "not FINISHED but has a goal count", r.season, r.match_id)
        for _, r in w[fin & ((w.home_goals < 0) | (w.away_goals < 0) | (w.home_goals + w.away_goals > 12))].iterrows():
            add("implausible_score", "warning", f"score {r.home_goals}-{r.away_goals}", r.season, r.match_id)
        for _, r in w[fin & ((w.ht_home_goals > w.home_goals) | (w.ht_away_goals > w.away_goals))].iterrows():
            add("halftime_exceeds_fulltime", "error", f"HT {r.ht_home_goals}-{r.ht_away_goals} vs FT {r.home_goals}-{r.away_goals}", r.season, r.match_id)
        # 5 season completeness (team count is NOT assumed; derived per season)
        for season, g in w.groupby("season"):
            n = len(set(g.home) | set(g.away))
            expected = n * (n - 1)
            have = int((g.match_status == "FINISHED").sum())
            if have < expected:
                sev = "info" if season == current else "warning"
                add("incomplete_season", sev, f"{n} teams -> {expected} fixtures expected; {have} finished, {len(g)} rows", season)
            elif len(g) > expected:
                add("more_matches_than_expected", "warning", f"{len(g)} rows > {expected} expected for {n} teams (playoffs or alias split?)", season)
            for team, c in pd.concat([g.home, g.away]).value_counts().items():
                if c > 2 * (n - 1):
                    add("team_match_count_high", "warning", f"{team}: {c} matches", season)
        # 6 stats availability / impossible values
        ff = w[fin]
        for season, g in ff.groupby("season"):
            both = g.home_shots.notna() & g.away_shots.notna()
            none = g.home_shots.isna() & g.away_shots.isna()
            if (~both).any():
                add("stats_not_available_both_teams", "warning",
                    f"{int((~both).sum())} of {len(g)} finished matches lack shots for both teams "
                    f"({int(none.sum())} have none)", season)
        for side in ("home", "away"):
            for c in STAT_COLS:
                col = f"{side}_{c}"
                for _, r in ff[ff[col] < 0].iterrows():
                    add("negative_stat", "error", f"{col}={r[col]}", r.season, r.match_id)
                for _, r in ff[ff[col] > SUSPICIOUS[c]].iterrows():
                    add("suspicious_stat", "warning", f"{col}={r[col]} (> {SUSPICIOUS[c]})", r.season, r.match_id)
            for _, r in ff[ff[f"{side}_shots_on_target"] > ff[f"{side}_shots"]].iterrows():
                add("shots_on_target_gt_shots", "error", f"{side}: {r[f'{side}_shots_on_target']} on target > {r[f'{side}_shots']} shots", r.season, r.match_id)
        # 7 robust outliers on match totals (IQR x3) -> info only
        for c in ("shots", "corners", "fouls"):
            tot = ff[f"home_{c}"] + ff[f"away_{c}"]
            q1, q3 = tot.quantile(.25), tot.quantile(.75)
            iqr = q3 - q1
            if pd.notna(iqr) and iqr > 0:
                for i in tot[(tot < q1 - 3 * iqr) | (tot > q3 + 3 * iqr)].index:
                    r = ff.loc[i]
                    add("outlier_total", "info", f"total {c}={tot[i]:.0f} (IQR rule)", r.season, r.match_id)
        # 8 source-level absent info
        if w.referee_id.isna().all():
            add("referee_not_provided", "info", "no referee data in any loaded file (referee features unavailable)")

    for check, sev, detail, season, mid in found:
        db.log_issue(conn, run_id, "validation", check, sev, detail, season=season, match_id=mid)
    conn.commit()
    return pd.DataFrame(found, columns=["check", "severity", "detail", "season", "match_id"])
