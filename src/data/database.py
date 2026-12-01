"""SQLite schema + helpers. Plain SQL kept portable so a PostgreSQL migration is mechanical."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS teams (
    team_id INTEGER PRIMARY KEY AUTOINCREMENT,
    team_name TEXT NOT NULL,                 -- first spelling seen in a source
    team_name_normalized TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS matches (
    match_id TEXT PRIMARY KEY,
    date_utc TEXT NOT NULL,                  -- ISO-8601 UTC
    kickoff_time_known INTEGER NOT NULL,     -- 0 = date only (00:00Z placeholder)
    season TEXT NOT NULL,
    competition TEXT NOT NULL,
    home_team_id INTEGER NOT NULL REFERENCES teams(team_id),
    away_team_id INTEGER NOT NULL REFERENCES teams(team_id),
    home_goals INTEGER, away_goals INTEGER,
    ht_home_goals INTEGER, ht_away_goals INTEGER,
    match_status TEXT NOT NULL,              -- FINISHED | SCHEDULED
    referee_id TEXT, referee_name TEXT,
    source TEXT NOT NULL,
    source_ref TEXT,                         -- e.g. csv line number
    raw_file_sha256 TEXT,
    collected_at_utc TEXT,
    last_updated TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_matches_season ON matches(season, date_utc);
CREATE TABLE IF NOT EXISTS match_statistics (
    match_id TEXT NOT NULL REFERENCES matches(match_id),
    team_id INTEGER NOT NULL REFERENCES teams(team_id),
    is_home INTEGER NOT NULL,
    shots INTEGER, shots_on_target INTEGER, corners INTEGER, fouls INTEGER,
    yellow_cards INTEGER, red_cards INTEGER,
    possession REAL, expected_goals REAL,    -- NULL = not provided by source
    source TEXT NOT NULL,
    last_updated TEXT NOT NULL,
    PRIMARY KEY (match_id, team_id)
);
CREATE TABLE IF NOT EXISTS live_snapshots (
    match_id TEXT NOT NULL, timestamp TEXT NOT NULL, minute INTEGER,
    home_score INTEGER, away_score INTEGER,
    home_shots INTEGER, away_shots INTEGER,
    home_shots_on_target INTEGER, away_shots_on_target INTEGER,
    home_corners INTEGER, away_corners INTEGER,
    home_yellow_cards INTEGER, away_yellow_cards INTEGER,
    home_red_cards INTEGER, away_red_cards INTEGER,
    home_fouls INTEGER, away_fouls INTEGER,
    possession_home REAL, possession_away REAL,
    PRIMARY KEY (match_id, timestamp)
);
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT, prediction_timestamp TEXT NOT NULL, prediction_type TEXT NOT NULL,
    model_version TEXT NOT NULL,
    predicted_probabilities TEXT, predicted_values TEXT, actual_values TEXT,
    prediction_status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS raw_files (
    raw_file_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL, season TEXT NOT NULL, location TEXT NOT NULL,
    local_path TEXT, sha256 TEXT NOT NULL, n_bytes INTEGER, n_rows INTEGER,
    collected_at_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS data_quality_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL, stage TEXT NOT NULL,   -- ingestion | validation
    check_name TEXT NOT NULL, severity TEXT NOT NULL,  -- info | warning | error
    season TEXT, match_id TEXT, detail TEXT, created_at_utc TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path: str | Path = ":memory:") -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def log_issue(conn, run_id, stage, check_name, severity, detail,
              season=None, match_id=None) -> None:
    conn.execute(
        "INSERT INTO data_quality_log (run_id, stage, check_name, severity, season,"
        " match_id, detail, created_at_utc) VALUES (?,?,?,?,?,?,?,?)",
        (run_id, stage, check_name, severity, season, match_id, detail, utc_now_iso()),
    )


def get_or_create_team(conn, raw_name: str, normalized: str) -> int:
    row = conn.execute("SELECT team_id FROM teams WHERE team_name_normalized=?",
                       (normalized,)).fetchone()
    if row:
        return int(row["team_id"])
    cur = conn.execute("INSERT INTO teams (team_name, team_name_normalized) VALUES (?,?)",
                       (raw_name, normalized))
    return int(cur.lastrowid)
