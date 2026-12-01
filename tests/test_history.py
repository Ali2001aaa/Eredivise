"""History builder + history views on SYNTHETIC data."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import final_test as FT
from src.evaluation import history as H
from src.features.pre_match import build_features
from src.ui import history_views as HV
from tests.synth import SEASONS, synthetic_wide

ALL = ["2020/21"] + SEASONS + ["2025/26", "2026/27"]
WIDE = synthetic_wide(ALL)
FEATS = build_features(WIDE)
SEL = json.loads((Path(__file__).resolve().parents[1] / "config" / "final_selection.json").read_text())
SEL_NOCB = {**SEL, "outcome": {**SEL["outcome"], "blend_components": ["logreg", "dixon_coles", "hgb"]}}


class TestBuildHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.lock = cls.tmp / "final.lock"
        FT.run_predictions(FEATS, SEL_NOCB, cls.tmp, cls.lock, min_train=40)
        cls.hist, cls.notes = H.build_history(FEATS, SEL, cls.tmp, cls.lock, min_train=40)

    def test_three_periods_each_with_its_own_season(self):
        o = self.hist["outcome"].merge(FEATS[["match_id", "season"]], on="match_id")
        by = o.groupby("period")["season"].agg(lambda s: set(s)).to_dict()
        self.assertEqual(set(by), {"validation_walk_forward", "final_test_frozen", "live_monitoring"})
        self.assertTrue(by["validation_walk_forward"] <= set(H.VALIDATION_SEASONS))
        self.assertEqual(by["final_test_frozen"], {"2025/26"})
        self.assertEqual(by["live_monitoring"], {"2026/27"})
        self.assertEqual(self.notes, [])

    def test_one_prediction_per_match_and_model(self):
        for name in ("outcome",):
            self.assertFalse(self.hist[name].duplicated(["match_id", "model"]).any())
        c = self.hist["counts"]
        self.assertFalse(c.duplicated(["match_id", "target", "model"]).any())

    def test_probabilities_and_chosen_count_models_only(self):
        o = self.hist["outcome"]
        self.assertTrue(np.allclose(o[["p_H", "p_D", "p_A"]].sum(axis=1), 1.0))
        self.assertEqual(set(o.model), set(H.OUTCOME_MODELS))
        c = self.hist["counts"]
        for t, m in zip(c["target"], c["model"]):
            self.assertEqual(SEL["counts"][t], m)
        self.assertEqual(set(self.hist["markets"].model), {"dixon_coles", "base_rate"})

    def test_frozen_period_equals_the_locked_files(self):
        frozen = self.hist["outcome"][self.hist["outcome"].period == "final_test_frozen"]
        raw = pd.read_csv(self.tmp / "final_test_oof_outcome.csv")
        raw = raw[raw.model.isin(H.OUTCOME_MODELS)]
        m = frozen.merge(raw, on=["match_id", "model"], suffixes=("", "_raw"))
        self.assertEqual(len(m), len(raw))
        self.assertTrue(np.allclose(m.p_H, m.p_H_raw))

    def test_without_lock_only_validation_is_built(self):
        hist, notes = H.build_history(FEATS, SEL, self.tmp, self.tmp / "no.lock", min_train=40)
        self.assertEqual(set(hist["outcome"].period), {"validation_walk_forward"})
        self.assertTrue(any("lock missing" in n.lower() for n in notes))

    def test_tampered_frozen_file_is_reported_not_silently_used(self):
        tmp = Path(tempfile.mkdtemp())
        lock = tmp / "l.lock"
        FT.run_predictions(FEATS, SEL_NOCB, tmp, lock, min_train=40)
        f = tmp / "final_test_oof_outcome.csv"
        f.write_text(f.read_text().replace("logreg", "logreg ", 1))
        hist, notes = H.build_history(FEATS, SEL, tmp, lock, min_train=40)
        self.assertTrue(any("not included" in n for n in notes))
        self.assertNotIn("final_test_frozen", set(hist["outcome"].period))

    def test_save_and_load_roundtrip(self):
        d = Path(tempfile.mkdtemp())
        H.save_history(self.hist, d)
        back = H.load_history(d)
        self.assertEqual(len(back["outcome"]), len(self.hist["outcome"]))
        self.assertIsNone(H.load_history(Path(tempfile.mkdtemp())))


class TestHistoryViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hist = TestBuildHistory.hist if hasattr(TestBuildHistory, "hist") else None
        if cls.hist is None:
            TestBuildHistory.setUpClass()
            cls.hist = TestBuildHistory.hist

    def test_outcome_table_and_summary(self):
        t = HV.outcome_table(self.hist, FEATS)
        self.assertTrue(((t.p_actual > 0) & (t.p_actual <= 1)).all())
        self.assertTrue(t.correct.dtype == bool)
        s = HV.outcome_summary(t)
        self.assertAlmostEqual(s["log_loss"], float(-np.log(t.p_actual).mean()))
        self.assertIn("base_log_loss", s)
        self.assertEqual(len(HV.outcome_table(self.hist, FEATS, season="2024/25")), (t.season == "2024/25").sum())
        team = t.home.iloc[0]
        tt = HV.outcome_table(self.hist, FEATS, team=team)
        self.assertTrue(((tt.home == team) | (tt.away == team)).all())
        self.assertTrue(HV.outcome_table(self.hist, FEATS, season="1999/00").empty)
        self.assertEqual(HV.outcome_summary(pd.DataFrame()), {"n": 0})

    def test_rolling_and_calibration(self):
        t = HV.outcome_table(self.hist, FEATS)
        r = HV.rolling_outcome(t, window=20)
        self.assertEqual(list(r.columns), ["date", "Модель", "Простые частоты лиги"])
        self.assertTrue(r.date.is_monotonic_increasing)
        c = HV.calibration_points(t, "H", 4)
        self.assertEqual(int(c.n.sum()), len(t))
        self.assertTrue(HV.rolling_outcome(t.head(5)).empty)

    def test_counts_views(self):
        for side in ("home", "away", "total"):
            t = HV.counts_table(self.hist, FEATS, "corners", side)
            self.assertTrue((t.lo <= t.hi).all())
            self.assertTrue(np.allclose(t.error, t.actual - t.predicted))
            s = HV.counts_summary(t)
            self.assertTrue(0 <= s["coverage"] <= 1)
            m = HV.monthly_error(t)
            self.assertEqual(int(m.n.sum()), len(t))
            self.assertEqual(int(HV.actual_distribution(t)["count"].sum()), len(t))
        t = HV.counts_table(self.hist, FEATS, "goals", "home", season="2025/26")
        self.assertEqual(set(t.season), {"2025/26"})
        tot = HV.counts_table(self.hist, FEATS, "goals", "total")
        self.assertTrue(np.allclose(tot.actual, FEATS.set_index("match_id").loc[tot.match_id, ["y_home_goals", "y_away_goals"]].sum(axis=1)))

    def test_markets_views(self):
        for mk in HV.MARKETS:
            t = HV.markets_table(self.hist, FEATS, mk)
            self.assertTrue(set(t.actual) <= {0.0, 1.0})
            s = HV.markets_summary(t)
            self.assertTrue(0 <= s["observed"] <= 1)
            self.assertIn("base_log_loss", s)
        t = HV.markets_table(self.hist, FEATS, "over_2.5")
        tot = t.y_home_goals + t.y_away_goals
        self.assertTrue(((tot > 2.5).astype(float) == t.actual).all())

    def test_filters_listing(self):
        self.assertEqual(HV.seasons_available(self.hist, FEATS), ["2023/24", "2024/25", "2025/26", "2026/27"])
        self.assertTrue(len(HV.teams_available(self.hist, FEATS, "2026/27")) >= 8)


if __name__ == "__main__":
    unittest.main()
