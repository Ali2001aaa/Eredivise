"""Unit tests for Phase 1. All CSV fixtures below are SYNTHETIC and exist only to exercise code paths;
they are built in memory and never written to the real database."""
import io
import unittest

import pandas as pd

from src.data import database as db
from src.data.ingestion import IngestionError, ingest, normalize_team_name, parse_football_data
from src.data.providers import RawSeasonFile
from src.data.validation import coverage_report, run_validation

HEADER = "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HS,AS,HST,AST,HF,AF,HC,AC,HY,AY,HR,AR"


def raw(rows, season="2024/25", header=HEADER):
    text = "\ufeff" + header + "\n" + "\n".join(rows) + "\n"
    df = pd.read_csv(io.BytesIO(text.encode()), encoding="utf-8-sig", dtype=str)
    return RawSeasonFile(season, df, "synthetic-test", "memory", "x" * 64, len(text), "2026-01-01T00:00:00Z")


def fresh():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


R1 = "N1,09/08/2024,19:00,Alpha,Beta,2,1,H,1,0,10,5,4,2,12,9,6,3,1,2,0,0"


class TestNormalization(unittest.TestCase):
    def test_accents_case_and_alias(self):
        self.assertEqual(normalize_team_name("  FC  Zwölle "), "fc zwolle")
        self.assertEqual(normalize_team_name("For Sittard", {"for sittard": "fortuna sittard"}), "fortuna sittard")


class TestParsing(unittest.TestCase):
    def test_bst_kickoff_converted_to_utc_and_bom_ok(self):
        m, s, _ = parse_football_data(raw([R1]), aliases={})
        self.assertEqual(m.iloc[0].date_utc, "2024-08-09T18:00:00Z")  # 19:00 BST (assumed UK time)
        self.assertEqual(m.iloc[0].kickoff_time_known, 1)
        self.assertEqual(len(s), 2)

    def test_missing_stats_stay_null_not_zero(self):
        row = "N1,10/08/2024,15:30,Alpha,Gamma,1,1,D,0,0,,,,,,,,,,,,"
        _, s, _ = parse_football_data(raw([row]), aliases={})
        self.assertTrue(s[["shots", "corners", "fouls"]].isna().all().all())

    def test_missing_optional_columns_do_not_crash(self):
        r = raw(["N1,09/08/2024,Alpha,Beta,2,1"], header="Div,Date,HomeTeam,AwayTeam,FTHG,FTAG")
        m, s, issues = parse_football_data(r, aliases={})
        self.assertEqual(m.iloc[0].kickoff_time_known, 0)
        self.assertEqual(m.iloc[0].date_utc, "2024-08-09T00:00:00Z")
        self.assertTrue(s.shots.isna().all())
        self.assertTrue(any(i["check"] == "stat_columns_absent" for i in issues))

    def test_missing_required_column_raises_clear_error(self):
        with self.assertRaises(IngestionError):
            parse_football_data(raw(["N1,1"], header="Div,Foo"), aliases={})

    def test_bad_rows_are_logged_not_silently_dropped(self):
        rows = [R1, "N1,notadate,19:00,Alpha,Beta,1,0,H,0,0,1,1,1,1,1,1,1,1,1,1,0,0"]
        m, _, issues = parse_football_data(raw(rows), aliases={})
        self.assertEqual(len(m), 1)
        self.assertTrue(any(i["check"] == "row_excluded_missing_key" for i in issues))

    def test_duplicates_logged_first_kept(self):
        m, _, issues = parse_football_data(raw([R1, R1]), aliases={})
        self.assertEqual(len(m), 1)
        self.assertTrue(any(i["check"] == "duplicate_match_in_source" for i in issues))

    def test_unplayed_fixture_is_scheduled(self):
        m, _, _ = parse_football_data(raw(["N1,20/12/2026,19:00,Alpha,Beta,,,,,,,,,,,,,,,,,"]), aliases={})
        self.assertEqual(m.iloc[0].match_status, "SCHEDULED")


class TestLoadAndValidate(unittest.TestCase):
    def test_ingest_is_idempotent(self):
        conn = fresh()
        ingest(conn, raw([R1]), "r1", aliases={})
        ingest(conn, raw([R1]), "r2", aliases={})
        self.assertEqual(conn.execute("SELECT COUNT(*) c FROM matches").fetchone()["c"], 1)
        self.assertEqual(conn.execute("SELECT COUNT(*) c FROM match_statistics").fetchone()["c"], 2)

    def test_provenance_stored(self):
        conn = fresh()
        ingest(conn, raw([R1]), "r1", aliases={})
        row = conn.execute("SELECT source, source_ref, raw_file_sha256, collected_at_utc FROM matches").fetchone()
        self.assertEqual(row["source"], "synthetic-test")
        self.assertEqual(row["source_ref"], "line 2")
        self.assertEqual(row["collected_at_utc"], "2026-01-01T00:00:00Z")

    def test_validation_flags_impossible_values(self):
        conn = fresh()
        bad = "N1,10/08/2024,15:30,Alpha,Gamma,1,0,H,2,0,5,4,9,2,12,9,6,3,1,2,0,0"  # SoT 9 > shots 5; HT 2 > FT 1
        ingest(conn, raw([R1, bad]), "r1", aliases={})
        checks = set(run_validation(conn, "v1")["check"])
        self.assertIn("shots_on_target_gt_shots", checks)
        self.assertIn("halftime_exceeds_fulltime", checks)
        self.assertIn("incomplete_season", checks)  # 3 teams need 6 fixtures

    def test_validation_flags_date_outside_season(self):
        conn = fresh()
        ingest(conn, raw(["N1,09/08/2019,19:00,Alpha,Beta,2,1,H,1,0,10,5,4,2,12,9,6,3,1,2,0,0"]), "r1", aliases={})
        self.assertIn("date_outside_season_window", set(run_validation(conn, "v1")["check"]))

    def test_validation_logs_to_table_and_never_deletes(self):
        conn = fresh()
        ingest(conn, raw([R1]), "r1", aliases={})
        run_validation(conn, "v1")
        self.assertGreater(conn.execute("SELECT COUNT(*) c FROM data_quality_log WHERE run_id='v1'").fetchone()["c"], 0)
        self.assertEqual(conn.execute("SELECT COUNT(*) c FROM matches").fetchone()["c"], 1)

    def test_coverage_counts_only_when_both_teams_present(self):
        conn = fresh()
        full = R1
        none = "N1,10/08/2024,15:30,Alpha,Gamma,1,1,D,0,0,,,,,,,,,,,,"
        ingest(conn, raw([full, none]), "r1", aliases={})
        cov = coverage_report(conn).iloc[0]
        self.assertEqual(cov["finished"], 2)
        self.assertEqual(cov["shots_%"], 50.0)
        self.assertEqual(cov["expected_goals_%"], 0.0)  # source gave no xG -> 0%, not hidden

    def test_empty_db_validation_does_not_crash(self):
        out = run_validation(fresh(), "v0")
        self.assertEqual(out.iloc[0]["check"], "no_data")


if __name__ == "__main__":
    unittest.main()
