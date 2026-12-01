"""Parse a RawSeasonFile into normalized rows and load them. Nothing is dropped silently:
every excluded/ambiguous row is written to data_quality_log."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings
from src.data import database as db
from src.data.providers import RawSeasonFile

STAT_MAP = {
    "shots": ("HS", "AS"), "shots_on_target": ("HST", "AST"),
    "corners": ("HC", "AC"), "fouls": ("HF", "AF"),
    "yellow_cards": ("HY", "AY"), "red_cards": ("HR", "AR"),
}
INT_STATS = list(STAT_MAP)


class IngestionError(ValueError):
    pass


def load_aliases(path: Path = settings.ALIASES_PATH) -> dict:
    if not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def normalize_team_name(name: str, aliases: dict | None = None) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return (aliases or {}).get(s, s)


def _slug(name) -> str | None:
    if name is None or (isinstance(name, float) and np.isnan(name)) or pd.isna(name):
        return None
    return normalize_team_name(name).replace(" ", "-")


def make_match_id(season: str, date_str: str, home_norm: str, away_norm: str) -> str:
    h = hashlib.sha1(f"{date_str}|{home_norm}|{away_norm}".encode()).hexdigest()[:10]
    return f"{settings.DIVISION_CODE}-{settings.season_code(season)}-{h}"


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def parse_football_data(raw: RawSeasonFile, aliases: dict | None = None):
    """Returns (matches_df, stats_df, issues). issues = list of dicts for the quality log."""
    aliases = aliases if aliases is not None else load_aliases()
    df = raw.df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in ("Date", "HomeTeam", "AwayTeam") if c not in df.columns]
    if missing:
        raise IngestionError(f"{raw.season}: required columns missing: {missing}")
    df = df.dropna(how="all").copy()
    df["_line"] = df.index + 2  # header = line 1
    issues: list[dict] = []

    def issue(check, severity, detail, row=None):
        issues.append(dict(check=check, severity=severity, detail=detail,
                           season=raw.season, line=None if row is None else int(row)))

    d = pd.to_datetime(df["Date"], format="mixed", dayfirst=True, errors="coerce")
    bad = d.isna() | df["HomeTeam"].isna() | df["AwayTeam"].isna()
    for _, r in df[bad].iterrows():
        issue("row_excluded_missing_key", "error",
              f"Excluded csv line {r['_line']}: Date/HomeTeam/AwayTeam missing or unparseable "
              f"(Date={r['Date']!r}, Home={r['HomeTeam']!r}, Away={r['AwayTeam']!r})", r["_line"])
    df, d = df[~bad].copy(), d[~bad]

    known = pd.Series(False, index=df.index)
    utc = d.dt.tz_localize("UTC")  # fallback: date only
    if "Time" in df.columns:
        t = pd.to_datetime(df["Time"].astype("string"), format="%H:%M", errors="coerce")
        minutes = t.dt.hour * 60 + t.dt.minute
        local = d + pd.to_timedelta(minutes.fillna(0), unit="m")
        with_time = local.dt.tz_localize(settings.SOURCE_TIMEZONE, ambiguous="NaT",
                                         nonexistent="shift_forward").dt.tz_convert("UTC")
        known = minutes.notna() & with_time.notna()
        utc = with_time.where(known, utc)
    n_unknown = int((~known).sum())
    if n_unknown:
        issue("kickoff_time_unknown", "info",
              f"{n_unknown} of {len(df)} rows have no usable kickoff time; stored as date at 00:00Z "
              "with kickoff_time_known=0")

    home_raw, away_raw = df["HomeTeam"].str.strip(), df["AwayTeam"].str.strip()
    home_n = home_raw.map(lambda x: normalize_team_name(x, aliases))
    away_n = away_raw.map(lambda x: normalize_team_name(x, aliases))
    for raw_name, norm in set(zip(pd.concat([home_raw, away_raw]), pd.concat([home_n, away_n]))):
        if normalize_team_name(raw_name) != norm:
            issue("team_alias_applied", "info", f"Source name {raw_name!r} mapped to {norm!r}")

    date_key = d.dt.strftime("%Y-%m-%d")
    ids = [make_match_id(raw.season, k, h, a) for k, h, a in zip(date_key, home_n, away_n)]
    m = pd.DataFrame({
        "match_id": ids, "date_utc": utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kickoff_time_known": known.astype(int), "season": raw.season,
        "competition": settings.COMPETITION, "home_raw": home_raw, "away_raw": away_raw,
        "home_norm": home_n, "away_norm": away_n,
        "home_goals": _num(df["FTHG"] if "FTHG" in df else df.get("HG")),
        "away_goals": _num(df["FTAG"] if "FTAG" in df else df.get("AG")),
        "ht_home_goals": _num(df["HTHG"]) if "HTHG" in df else np.nan,
        "ht_away_goals": _num(df["HTAG"]) if "HTAG" in df else np.nan,
        "referee_name": df["Referee"].str.strip() if "Referee" in df else None,
        "source_ref": "line " + df["_line"].astype(str),
        "_line": df["_line"],
    }, index=df.index)
    m["referee_id"] = m["referee_name"].map(_slug) if "Referee" in df else None
    m["match_status"] = np.where(m["home_goals"].notna() & m["away_goals"].notna(),
                                 "FINISHED", "SCHEDULED")

    dup = m.duplicated(subset="match_id", keep="first")
    for _, r in m[dup].iterrows():
        issue("duplicate_match_in_source", "error",
              f"Duplicate of an earlier row (same date+teams) at csv line {r['_line']}: "
              f"{r['home_raw']} v {r['away_raw']} on {r['date_utc']}; first occurrence kept", r["_line"])
    keep = ~dup
    m, df = m[keep], df[keep]

    # stats: coerce, record values that were present but non-numeric
    stats_parts = []
    for side, is_home, idx in (("home", 1, 0), ("away", 0, 1)):
        s = pd.DataFrame({"match_id": m["match_id"],
                          "team_raw": m["home_raw"] if is_home else m["away_raw"],
                          "team_norm": m["home_norm"] if is_home else m["away_norm"],
                          "is_home": is_home})
        for stat, cols in STAT_MAP.items():
            col = cols[idx]
            if col in df.columns:
                s[stat] = _num(df[col])
                n_bad = int((s[stat].isna() & df[col].notna()).sum())
                if n_bad:
                    issue("non_numeric_stat", "warning", f"{n_bad} non-numeric values in {col}; stored as NULL")
            else:
                s[stat] = np.nan
        xg_col = "HxG" if is_home else "AxG"
        s["expected_goals"] = _num(df[xg_col]) if xg_col in df.columns else np.nan
        s["possession"] = np.nan  # not provided by this source
        stats_parts.append(s)
    stats = pd.concat(stats_parts, ignore_index=True)
    for c in ("shots",):  # source-wide absent columns are worth one line
        if c in STAT_MAP and STAT_MAP[c][0] not in raw.df.columns:
            issue("stat_columns_absent", "warning",
                  f"{raw.season}: source file has no match-statistics columns (HS/AS etc.)")
    return m.drop(columns=["_line"]), stats, issues


def _py(v):
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return int(f) if f.is_integer() else f
    return v


def ingest(conn, raw: RawSeasonFile, run_id: str, aliases: dict | None = None) -> dict:
    """Idempotent: re-ingesting the same file updates rows in place."""
    m, stats, issues = parse_football_data(raw, aliases)
    now = db.utc_now_iso()
    cur = conn.execute(
        "INSERT INTO raw_files (source, season, location, local_path, sha256, n_bytes, n_rows,"
        " collected_at_utc) VALUES (?,?,?,?,?,?,?,?)",
        (raw.source, raw.season, raw.location, raw.local_path, raw.sha256, raw.n_bytes,
         len(raw.df), raw.collected_at_utc))
    team_ids = {}
    for raw_name, norm in pd.concat([m[["home_raw", "home_norm"]].set_axis(["r", "n"], axis=1),
                                     m[["away_raw", "away_norm"]].set_axis(["r", "n"], axis=1)]).drop_duplicates("n").itertuples(index=False):
        team_ids[norm] = db.get_or_create_team(conn, raw_name, norm)

    for r in m.itertuples(index=False):
        conn.execute(
            """INSERT INTO matches (match_id, date_utc, kickoff_time_known, season, competition,
               home_team_id, away_team_id, home_goals, away_goals, ht_home_goals, ht_away_goals,
               match_status, referee_id, referee_name, source, source_ref, raw_file_sha256,
               collected_at_utc, last_updated)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(match_id) DO UPDATE SET
               date_utc=excluded.date_utc, kickoff_time_known=excluded.kickoff_time_known,
               home_goals=excluded.home_goals, away_goals=excluded.away_goals,
               ht_home_goals=excluded.ht_home_goals, ht_away_goals=excluded.ht_away_goals,
               match_status=excluded.match_status, referee_id=excluded.referee_id,
               referee_name=excluded.referee_name, source=excluded.source,
               source_ref=excluded.source_ref, raw_file_sha256=excluded.raw_file_sha256,
               collected_at_utc=excluded.collected_at_utc, last_updated=excluded.last_updated""",
            tuple(_py(x) for x in (r.match_id, r.date_utc, r.kickoff_time_known, r.season, r.competition,
                  team_ids[r.home_norm], team_ids[r.away_norm], r.home_goals, r.away_goals,
                  r.ht_home_goals, r.ht_away_goals, r.match_status, r.referee_id, r.referee_name,
                  raw.source, r.source_ref, raw.sha256, raw.collected_at_utc, now)))
    for r in stats.itertuples(index=False):
        conn.execute(
            """INSERT INTO match_statistics (match_id, team_id, is_home, shots, shots_on_target,
               corners, fouls, yellow_cards, red_cards, possession, expected_goals, source, last_updated)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(match_id, team_id) DO UPDATE SET
               is_home=excluded.is_home, shots=excluded.shots, shots_on_target=excluded.shots_on_target,
               corners=excluded.corners, fouls=excluded.fouls, yellow_cards=excluded.yellow_cards,
               red_cards=excluded.red_cards, possession=excluded.possession,
               expected_goals=excluded.expected_goals, source=excluded.source,
               last_updated=excluded.last_updated""",
            tuple(_py(x) for x in (r.match_id, team_ids[r.team_norm], r.is_home, r.shots,
                  r.shots_on_target, r.corners, r.fouls, r.yellow_cards, r.red_cards,
                  r.possession, r.expected_goals, raw.source, now)))
    for i in issues:
        db.log_issue(conn, run_id, "ingestion", i["check"], i["severity"], i["detail"],
                     season=i["season"])
    conn.commit()
    return {"season": raw.season, "rows_in_file": len(raw.df), "matches_loaded": len(m),
            "rows_excluded_or_dup": len(raw.df.dropna(how='all')) - len(m),
            "sha256": raw.sha256, "issues_logged": len(issues)}
