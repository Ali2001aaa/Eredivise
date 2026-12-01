"""Phase 1 pipeline: download (or read) -> ingest -> validate -> coverage report.

  python -m scripts.run_phase1                       # warm-up + all configured seasons (2017/18 .. 2026/27)
  python -m scripts.run_phase1 --seasons 2024/25
  python -m scripts.run_phase1 --csv my.csv --season 2024/25   # manual upload
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from config import settings
from src.data import database as db
from src.data.ingestion import ingest
from src.data.providers import CsvFileProvider, FootballDataCoUkProvider, ProviderError
from src.data.validation import coverage_report, missing_by_column, run_validation


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="*", default=settings.INGEST_SEASONS)
    ap.add_argument("--csv"); ap.add_argument("--season")
    ap.add_argument("--db", default=str(settings.DB_PATH))
    a = ap.parse_args(argv)

    conn = db.connect(a.db); db.init_db(conn)
    run_id = db.utc_now_iso()
    jobs = ([(CsvFileProvider(a.csv), a.season)] if a.csv else
            [(FootballDataCoUkProvider(), s) for s in a.seasons])
    if a.csv and not a.season:
        print("--csv requires --season"); return 2

    for provider, season in jobs:
        try:
            summary = ingest(conn, provider.fetch_season(season), run_id)
            print(f"[ok]   {season}: {summary}")
        except (ProviderError, ValueError) as exc:
            db.log_issue(conn, run_id, "ingestion", "season_load_failed", "error", str(exc), season=season)
            conn.commit(); print(f"[FAIL] {season}: {exc}")

    issues = run_validation(conn, run_id)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
    print("\n=== Coverage (% of FINISHED matches with both teams' value) ===")
    print(coverage_report(conn).to_string(index=False))
    print("\n=== Teams per season (check for unmapped name variants) ===")
    for season, names in pd.read_sql(
            "SELECT m.season, t.team_name_normalized n FROM matches m JOIN teams t ON t.team_id IN (m.home_team_id,m.away_team_id)",
            conn).groupby("season")["n"]:
        print(season, len(set(names)), sorted(set(names)))
    print("\n=== Missing values by column ===")
    print(missing_by_column(conn).to_string())
    print("\n=== Validation findings by check/severity ===")
    if len(issues):
        print(issues.groupby(["severity", "check"]).size().to_string())
    print(f"\nFull log: SELECT * FROM data_quality_log WHERE run_id='{run_id}';  (db: {a.db})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
