"""Odds analysis, upload / refresh, API status, export. SYNTHETIC data only."""
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import database as db
from src.data.config_status import key_status
from src.data.export import export_matches, export_quality_log
from src.data.ingestion import ingest
from src.data.providers import ProviderError
from src.data.upload import UploadError, check_season, commit_upload, preview_upload, read_upload, refresh_from_provider
from src.data.validation import load_wide
from src.evaluation import odds_analysis as OA
from tests.synth import raw_file, season_csv


class TestOddsAnalysis(unittest.TestCase):
    def test_implied_probabilities_and_margin(self):
        imp = OA.implied({"H": 2.0, "D": 3.5, "A": 4.0})
        self.assertAlmostEqual(imp["overround"], 0.5 + 1 / 3.5 + 0.25 - 1)
        self.assertAlmostEqual(sum(imp["normalized"].values()), 1.0)
        self.assertAlmostEqual(imp["raw"]["H"], 0.5)
        with self.assertRaises(ValueError):
            OA.implied({"H": 1.0, "D": 3.5, "A": 4.0})

    def test_edge_and_ev_formulas(self):
        t = OA.edge_ev_table({"H": 0.55, "D": 0.25, "A": 0.20}, {"H": 2.0, "D": 3.5, "A": 4.0}).set_index("outcome")
        self.assertAlmostEqual(t.loc["H", "ev"], 0.55 * 2.0 - 1)
        norm_h = 0.5 / (0.5 + 1 / 3.5 + 0.25)
        self.assertAlmostEqual(t.loc["H", "edge_pp"], (0.55 - norm_h) * 100)
        self.assertAlmostEqual(t.p_market.sum(), 1.0)
        self.assertAlmostEqual(t.p_model.sum(), 1.0)

    def test_wilson_interval(self):
        lo, hi = OA.wilson(50, 100)
        self.assertAlmostEqual(lo, 0.404, places=2); self.assertAlmostEqual(hi, 0.596, places=2)
        self.assertTrue(np.isnan(OA.wilson(0, 0)[0]))
        self.assertGreaterEqual(OA.wilson(0, 10)[0], 0.0)

    def _hist(self, n=400, seed=0):
        rng = np.random.default_rng(seed)
        p = rng.dirichlet([4, 2, 3], n)
        y = np.array([rng.choice(["H", "D", "A"], p=q) for q in p])
        ids = [f"m{i}" for i in range(n)]
        hist = pd.DataFrame({"match_id": ids, "model": "logreg", "p_H": p[:, 0], "p_D": p[:, 1], "p_A": p[:, 2]})
        feats = pd.DataFrame({"match_id": ids, "y_result": y})
        odds = pd.DataFrame({"match_id": ids, "odds_h": 1 / p[:, 0] * 0.95, "odds_d": 1 / p[:, 1] * 0.95, "odds_a": 1 / p[:, 2] * 0.95})
        return hist, feats, odds

    def test_comparable_history_counts_and_roi(self):
        hist, feats, odds = self._hist()
        c = OA.comparable_history(hist, feats, odds, "H", 0.45, width=0.05)
        sel = hist[(hist.p_H - 0.45).abs() <= 0.05]
        self.assertEqual(c["n"], len(sel))
        self.assertEqual(c["hits"], int((feats.set_index("match_id").loc[sel.match_id, "y_result"] == "H").sum()))
        self.assertTrue(c["ci"][0] <= c["observed"] <= c["ci"][1])
        self.assertEqual(c["n_odds"], c["n"])
        j = hist[(hist.p_H - 0.45).abs() <= 0.05].merge(feats, on="match_id").merge(odds, on="match_id")
        manual = ((j.y_result == "H").astype(float) * j.odds_h - 1).mean()
        self.assertAlmostEqual(c["roi"], manual)                                   # ROI = mean(hit * odds - 1)
        self.assertLess(c["roi_ci"][0], c["roi"]); self.assertGreater(c["roi_ci"][1], c["roi"])
        none = OA.comparable_history(hist, feats, None, "H", 0.45)
        self.assertEqual(none["n_odds"], 0)
        self.assertTrue(np.isnan(none["roi"]))
        self.assertEqual(OA.comparable_history(hist, feats, odds, "H", 0.99)["n"], 0)

    def test_basis_assessment_never_recommends(self):
        good = {"n": 300, "hits": 150, "observed": .5, "ci": (.44, .56), "mean_predicted": .5, "n_odds": 300, "roi": .1, "roi_ci": (.02, .18)}
        small = {**good, "n": 20, "ci": (.3, .7), "n_odds": 20}
        r = OA.assess_basis(small, .5, "ok", "none")
        self.assertTrue(any("Мало сопоставимых" in x for x in r["reasons"]))
        self.assertTrue(any("не показала преимущества" in x for x in r["reasons"]))
        self.assertTrue(r["verdict"].startswith("Нет оснований"))
        poor = OA.assess_basis({**good, "observed": .35, "ci": (.30, .41), "mean_predicted": .5}, .5, "ok", "supported")
        self.assertTrue(any("Калибровка" in x for x in poor["reasons"]))
        insuff = OA.assess_basis(good, .5, "insufficient", "supported")
        self.assertTrue(any("надёжность" in x for x in insuff["reasons"]))
        clean = OA.assess_basis(good, .5, "ok", "supported")
        self.assertEqual(clean["reasons"], [])
        self.assertIn("не доказательство", clean["verdict"])
        for rr in (r, poor, insuff, clean):
            self.assertNotIn("рекомендуем", rr["verdict"].lower())


class TestUpload(unittest.TestCase):
    def setUp(self):
        self.conn = db.connect(":memory:")
        db.init_db(self.conn)
        ingest(self.conn, raw_file("2022/23", 101), "base", aliases={})
        self.content = season_csv("2022/23", 101).encode()

    def test_season_format(self):
        self.assertEqual(check_season(" 2024/25 "), "2024/25")
        for bad in ("2024", "2024/26", "24/25", "2024-25", ""):
            with self.assertRaises(UploadError):
                check_season(bad)

    def test_read_validation_errors_are_clear(self):
        with self.assertRaises(UploadError) as e:
            read_upload(b"", "2022/23")
        with self.assertRaises(UploadError) as e2:
            read_upload(b"Foo,Bar\n1,2\n", "2022/23")
        self.assertIn("обязательных колонок", str(e2.exception))
        with self.assertRaises(UploadError):
            read_upload(b"Date,HomeTeam,AwayTeam\n01/01/2023,A,B\n", "2022/23")       # no score columns
        raw = read_upload(self.content, "2022/23", "my.csv")
        self.assertEqual((raw.source, raw.location), ("manual-csv", "my.csv"))
        self.assertEqual(len(raw.sha256), 64)

    def test_preview_counts_new_changed_unchanged_without_writing(self):
        lines = self.content.decode().strip().split("\n")
        cells = lines[1].split(",")
        cells[5] = str(int(cells[5]) + 3)                                        # change one home score
        lines[1] = ",".join(cells)
        lines.append("N1,01/05/2023,15:00,T1,T2,2,2,D,0,0,5,5,2,2,10,10,4,4,1,1,0,0")  # a new fixture
        raw = read_upload(("\n".join(lines) + "\n").encode(), "2022/23")
        before = self.conn.execute("SELECT COUNT(*) c FROM matches").fetchone()["c"]
        p = preview_upload(self.conn, raw)
        self.assertEqual((p["new"], p["changed"], p["unchanged"]), (1, 1, before - 1))
        self.assertEqual(self.conn.execute("SELECT COUNT(*) c FROM matches").fetchone()["c"], before)
        self.assertIn("HS", p["stat_columns_present"])

    def test_commit_saves_raw_copy_logs_and_is_idempotent(self):
        tmp = Path(tempfile.mkdtemp())
        raw = read_upload(self.content, "2023/24")                                # a different season -> all new
        res = commit_upload(self.conn, raw, self.content, save_dir=tmp)
        self.assertTrue(Path(res["saved_to"]).exists())
        self.assertEqual(Path(res["saved_to"]).read_bytes(), self.content)
        self.assertEqual(res["summary"]["matches_loaded"], 56)
        n = self.conn.execute("SELECT COUNT(*) c FROM matches WHERE season='2023/24'").fetchone()["c"]
        src = self.conn.execute("SELECT DISTINCT source FROM matches WHERE season='2023/24'").fetchall()
        self.assertEqual((n, [r["source"] for r in src]), (56, ["manual-csv"]))
        commit_upload(self.conn, read_upload(self.content, "2023/24"), self.content, save_dir=tmp)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) c FROM matches WHERE season='2023/24'").fetchone()["c"], 56)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) c FROM raw_files WHERE source='manual-csv'").fetchone()["c"], 2)

    def test_refresh_reports_failures_per_season(self):
        class FakeProvider:
            def fetch_season(self, season):
                if season == "2099/00":
                    raise ProviderError("Download failed for 2099/00")
                return raw_file(season, 5)
        res = refresh_from_provider(self.conn, FakeProvider(), ["2023/24", "2099/00"])
        self.assertEqual([(r["season"], r["ok"]) for r in res], [("2023/24", True), ("2099/00", False)])
        self.assertIn("Download failed", res[1]["error"])
        logged = self.conn.execute("SELECT COUNT(*) c FROM data_quality_log WHERE check_name='season_load_failed'").fetchone()["c"]
        self.assertEqual(logged, 1)


class TestStatusAndExport(unittest.TestCase):
    def test_key_status_reports_presence_never_values(self):
        rows = key_status(env={"API_FOOTBALL_KEY": "secret-value"}, secrets={"FOOTBALL_DATA_ORG_TOKEN": "tok"})
        self.assertEqual({r["name"]: r["configured"] for r in rows}, {"API_FOOTBALL_KEY": True, "FOOTBALL_DATA_ORG_TOKEN": True})
        self.assertNotIn("secret-value", str(rows))
        self.assertNotIn("tok", str([r["where"] for r in rows]))
        none = key_status(env={}, secrets={})
        self.assertFalse(any(r["configured"] for r in none))

    def test_exports(self):
        conn = db.connect(":memory:"); db.init_db(conn)
        ingest(conn, raw_file("2022/23", 101), "r1", aliases={})
        wide = load_wide(conn)
        e = export_matches(wide)
        self.assertEqual(len(e), len(wide))
        self.assertTrue({"date_utc", "home", "away", "home_goals", "home_corners", "source", "match_id"} <= set(e.columns))
        self.assertTrue(e.date_utc.is_monotonic_increasing)
        self.assertEqual(len(export_matches(wide, "2099/00")), 0)
        q = export_quality_log(conn)
        self.assertIn("check_name", q.columns)


if __name__ == "__main__":
    unittest.main()
