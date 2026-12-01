"""Final-test machinery tests on SYNTHETIC data (seasons 2020/21..2026/27 generated in memory)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import final_test as FT
from src.evaluation.walk_forward import walk_forward
from src.features.pre_match import build_features
from tests.synth import SEASONS, synthetic_wide

ALL = ["2020/21"] + SEASONS + ["2025/26", "2026/27"]
WIDE = synthetic_wide(ALL)
FEATS = build_features(WIDE)
SEL = {"outcome": {"primary": "logreg", "also_reported": ["dixon_coles", "blend_equal"],
                   "blend_components": ["logreg", "dixon_coles", "hgb"], "reference": "league_frequency", "calibration": "none"},
       "counts": {"corners": "glm_nb", "goals": "glm_poisson", "red_cards": "league_mean_poisson"},
       "count_reference": "league_mean_poisson", "goal_markets": {"model": "dixon_coles", "reference": "base_rate"}}
NOOP = {"m": lambda t, b: pd.DataFrame({"x": np.arange(len(b))})}


class TestUnlock(unittest.TestCase):
    def test_final_season_locked_without_unlock(self):
        with self.assertRaises(ValueError):
            walk_forward(FEATS, ["2025/26"], NOOP, 28, 40)

    def test_unlock_only_permits_exactly_final_season(self):
        for bad in (["2026/27"], ["2024/25", "2025/26"], ["2025/26", "2026/27"], ["2020/21"]):
            with self.assertRaises(ValueError):
                walk_forward(FEATS, bad, NOOP, 28, 40, unlock_final_test=True)

    def test_training_windows_in_final_test(self):
        seen = []
        walk_forward(FEATS, ["2025/26"], {"m": lambda t, b: (seen.append((t["date_utc"].max(), b["date_utc"].min(), set(t["season"])))
                                                          or pd.DataFrame({"x": np.arange(len(b))}))}, 28, 40,
                     unlock_final_test=True)
        self.assertGreaterEqual(len(seen), 4)   # synthetic season = 14 weekly rounds = 4 blocks of 28 days
        for tmax, bmin, seasons in seen:
            self.assertLess(tmax, bmin)
            self.assertNotIn("2026/27", seasons)
            self.assertNotIn("2020/21", seasons)
            self.assertIn("2024/25", seasons)
        self.assertTrue(any("2025/26" in s for _, _, s in seen))       # earlier 2025/26 blocks train later ones
        self.assertFalse("2025/26" in seen[0][2])                      # but the first block sees none of its own season


class TestOneShot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.lock_path = cls.tmp / "final.lock"
        cls.lock = FT.run_predictions(FEATS, SEL, cls.tmp, cls.lock_path, min_train=40)

    def test_lock_written_and_second_run_refused(self):
        self.assertTrue(self.lock_path.exists())
        self.assertIn("outcome", self.lock["files"])
        with self.assertRaises(FT.FinalTestAlreadyRun):
            FT.run_predictions(FEATS, SEL, self.tmp, self.lock_path, min_train=40)

    def test_predictions_only_cover_final_season(self):
        preds = FT.load_predictions(FEATS, self.tmp, self.lock_path)
        for k, df in preds.items():
            self.assertEqual(set(FEATS.loc[df.index, "season"]), {"2025/26"}, k)
        o = preds["outcome"]
        self.assertTrue(np.allclose(o[["p_H", "p_D", "p_A"]].sum(axis=1), 1.0))
        self.assertTrue({"logreg", "dixon_coles", "blend_equal", "league_frequency"} <= set(o.model))

    def test_tampering_with_frozen_predictions_is_detected(self):
        tmp = Path(tempfile.mkdtemp())
        lock = tmp / "l.lock"
        FT.run_predictions(FEATS, SEL, tmp, lock, min_train=40)
        f = tmp / "final_test_oof_outcome.csv"
        f.write_text(f.read_text().replace("logreg", "logreg ", 1))
        with self.assertRaises(RuntimeError):
            FT.load_predictions(FEATS, tmp, lock)

    def test_report_and_verdicts(self):
        preds = FT.load_predictions(FEATS, self.tmp, self.lock_path)
        T = FT.report(FEATS, SEL, preds, pd.DataFrame(), self.tmp)
        self.assertTrue((self.tmp / "final_test_reliability_raw.png").exists())
        self.assertEqual(T["outcome"].model.iloc[0] in set(preds["outcome"].model), True)
        v = T["verdicts"]
        self.assertTrue(v.hypothesis.str.startswith("H1").any())
        self.assertTrue(v.hypothesis.str.startswith("H4 corners/home").any())
        self.assertTrue(v.hypothesis.str.startswith("H5").any())
        self.assertIn("NOT EVALUATED", set(v.result))                  # no odds supplied -> H3 says so, not silent
        self.assertFalse(v.hypothesis.str.contains("red_cards").any())  # chosen == reference -> nothing to compare
        self.assertEqual(set(T["counts"].role), {"chosen", "reference"})


    def test_post_hoc_market_supplement_does_not_touch_the_verdict(self):
        preds = FT.load_predictions(FEATS, self.tmp, self.lock_path)
        ids = FEATS.loc[preds["outcome"].index, "match_id"].drop_duplicates().to_numpy()
        rng = np.random.default_rng(11)
        alt = pd.DataFrame({"match_id": ids, "odds_h": rng.uniform(1.5, 3, len(ids)), "odds_d": rng.uniform(3, 4, len(ids)),
                            "odds_a": rng.uniform(2, 6, len(ids))})
        base = FT.report(FEATS, SEL, preds, pd.DataFrame(), self.tmp)
        withalt = FT.report(FEATS, SEL, preds, pd.DataFrame(), self.tmp, odds_alt=alt)
        self.assertTrue(base["vs_market_all_matches"].empty)
        self.assertFalse(withalt["vs_market_all_matches"].empty)
        pd.testing.assert_frame_equal(base["verdicts"], withalt["verdicts"])          # H3 stays as pre-declared


class TestVerdictLogic(unittest.TestCase):
    def test_h1_and_market_wording(self):
        T = {"outcome_bootstrap": pd.DataFrame([{"model": "logreg", "vs": "league_frequency", "mean_diff": -0.1, "ci_low": -0.15, "ci_high": -0.05},
                                                {"model": "dixon_coles", "vs": "logreg", "mean_diff": 0.001, "ci_low": -0.01, "ci_high": 0.012}]),
             "vs_market": pd.DataFrame([{"model": "logreg", "model_log_loss": .95, "market_log_loss": .92, "avg_overround": .03,
                                         "mean_diff": .03, "ci_low": .01, "ci_high": .05}]),
             "counts_bootstrap": pd.DataFrame(), "goal_markets": pd.DataFrame()}
        v = FT.verdicts(T, SEL).set_index("hypothesis")["result"]
        self.assertEqual(v["H1 primary beats league-frequency baseline"], "SUPPORTED")
        self.assertEqual(v["H2 dixon_coles vs logreg"], "NO DIFFERENCE DETECTED")
        self.assertTrue(v["H3 primary vs bookmaker closing odds"].startswith("MARKET BETTER"))


if __name__ == "__main__":
    unittest.main()
