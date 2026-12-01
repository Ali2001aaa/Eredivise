"""Phase 4 core tests (registry, production gates, fixture features, prediction, risk). SYNTHETIC data only."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.evaluation import risk
from src.features.pre_match import build_features, build_state, feature_columns, fixture_features, season_of
from src.models import production as PR
from src.models.registry import ModelNotFound, ModelRegistry
from src.prediction.pre_match import PredictionUnavailable, load_reliability, predict_fixture
from tests.synth import SEASONS, synthetic_wide

ALL = ["2020/21"] + SEASONS + ["2025/26", "2026/27"]
WIDE = synthetic_wide(ALL)
FEATS, STATE = build_state(WIDE)
FCOLS = feature_columns(FEATS)
SEL = json.loads((Path(__file__).resolve().parents[1] / "config" / "final_selection.json").read_text())
REL = load_reliability()
LAST = WIDE[WIDE.match_status == "FINISHED"].date_utc.str[:10].max()


def same(a, b):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), equal_nan=True, rtol=1e-9, atol=1e-9)


class TestFixtureFeatures(unittest.TestCase):
    def test_equals_features_of_an_appended_scheduled_row(self):
        fx = fixture_features(STATE, "t1", "t2", "2026-12-05")
        extra = pd.DataFrame([{"match_id": "X", "date_utc": "2026-12-05T12:00:00Z", "season": "2026/27",
                               "home": "t1", "away": "t2", "match_status": "SCHEDULED"}])
        f2 = build_features(pd.concat([WIDE, extra], ignore_index=True))
        self.assertTrue(same(fx[FCOLS], f2[f2.match_id == "X"][FCOLS]))

    def test_does_not_mutate_state_and_new_season_elo_not_committed(self):
        elo_before, last_before = dict(STATE.elo), dict(STATE.last_season)
        fixture_features(STATE, "t1", "new", "2027-09-01")      # a later season: Elo regression must not be committed
        self.assertEqual(elo_before, STATE.elo)
        self.assertEqual(last_before, STATE.last_season)

    def test_past_dates_and_same_team_rejected(self):
        with self.assertRaises(ValueError):
            fixture_features(STATE, "t1", "t2", LAST)
        with self.assertRaises(ValueError):
            fixture_features(STATE, "t1", "t2", "2020-01-01")
        with self.assertRaises(ValueError):
            fixture_features(STATE, "t1", "t1", "2026-12-05")

    def test_season_of(self):
        self.assertEqual(season_of("2026-08-14"), "2026/27")
        self.assertEqual(season_of("2027-03-01"), "2026/27")
        self.assertEqual(season_of("2027-07-01"), "2027/28")

    def test_unknown_team_gets_zero_history(self):
        fx = fixture_features(STATE, "t1", "brand new fc", "2026-12-05")
        self.assertEqual(int(fx.a_n_prior.iloc[0]), 0)
        self.assertEqual(fx.a_elo.iloc[0], 1450.0)


class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.reg = ModelRegistry(self.tmp)

    def test_empty_registry_message(self):
        self.assertEqual(self.reg.list_versions(), [])
        with self.assertRaises(ModelNotFound):
            self.reg.load()

    def test_save_promote_load_roundtrip_and_immutability(self):
        bundle, meta = PR.train_bundle(FEATS, SEL, require_lock=False)
        v = self.reg.save(bundle, meta)
        self.assertIsNone(self.reg.current_version())            # saving never promotes
        self.reg.promote(v, "test")
        b2, m2 = self.reg.load()
        self.assertEqual(m2["version"], v)
        for k in ("trained_at_utc", "train_data", "feature_schema_version", "selection_sha256", "random_seed", "libraries"):
            self.assertIn(k, m2)
        fx = fixture_features(STATE, "t1", "t2", "2026-12-05")
        self.assertTrue(np.allclose(bundle["logreg"].predict_proba(fx), b2["logreg"].predict_proba(fx)))
        self.assertTrue(np.allclose(bundle["counts"]["corners"].predict(fx)["home"], b2["counts"]["corners"].predict(fx)["home"]))
        with self.assertRaises(FileExistsError):
            self.reg.save(b2, {**m2, "version": v})
        self.assertEqual(len(self.reg.list_versions()), 1)

    def test_production_training_requires_final_test_lock(self):
        with self.assertRaises(PR.FinalTestNotRun):
            PR.train_bundle(FEATS, SEL, require_lock=True, lock_path=self.tmp / "missing.lock")

    def test_production_trains_on_everything_except_warmup(self):
        _, meta = PR.train_bundle(FEATS, SEL, require_lock=False)
        self.assertIn("2026/27", meta["train_data"]["seasons"])
        self.assertNotIn("2020/21", meta["train_data"]["seasons"])
        self.assertEqual(meta["train_data"]["warmup_used_for_features_only"], ["2020/21"])
        self.assertEqual(meta["train_data"]["last_date"], LAST)


class TestRetrainGates(unittest.TestCase):
    PASS = {"passes": True, "n": 100, "logreg_log_loss": .9, "baseline_log_loss": 1.0}
    FAIL = {"passes": False, "n": 100, "logreg_log_loss": 1.1, "baseline_log_loss": 1.0}

    def setUp(self):
        self.reg = ModelRegistry(Path(tempfile.mkdtemp()))

    def _retrain(self, feats=FEATS, sanity=None, **kw):
        with mock.patch.object(PR, "sanity_gate", return_value=sanity or self.PASS):
            return PR.retrain(feats, SEL, self.reg, require_lock=False, **kw)

    def test_first_model_promoted_then_no_new_data_keeps_champion(self):
        d1 = self._retrain()
        self.assertEqual((d1["promoted"], d1["status"]), (True, "first_model"))
        d2 = self._retrain()
        self.assertFalse(d2["promoted"])
        self.assertEqual(self.reg.current_version(), d1["version"])
        self.assertEqual(len(self.reg.list_versions()), 2)         # candidate saved, champion untouched
        d3 = self._retrain(force=True)
        self.assertEqual((d3["promoted"], d3["status"]), (True, "forced"))

    def test_sanity_failure_blocks_promotion_even_with_force(self):
        d = self._retrain(sanity=self.FAIL, force=True)
        self.assertEqual(d["status"], "rejected_sanity")
        self.assertIsNone(self.reg.current_version())

    def test_challenger_compared_on_new_matches_only(self):
        old = WIDE[WIDE.date_utc.str[:10] <= "2026-09-12"]          # champion has not seen the later matches
        feats_old = build_features(old)
        self.assertEqual(self._retrain(feats_old)["status"], "first_model")
        d = self._retrain(FEATS)
        cmp_ = json.loads((self.reg.root / d["version"] / "metadata.json").read_text())["gate"]["comparison"]
        self.assertGreaterEqual(cmp_["n_new"], PR.MIN_NEW_MATCHES)
        self.assertIn(cmp_["status"], {"ok", "challenger_significantly_worse"})
        self.assertEqual(d["promoted"], cmp_["status"] == "ok")
        self.assertEqual(len(self.reg.list_versions()), 2)

    def test_significantly_worse_challenger_is_not_promoted(self):
        bundle, meta = PR.train_bundle(build_features(WIDE[WIDE.date_utc.str[:10] <= "2026-09-12"]), SEL, require_lock=False)
        with mock.patch.object(PR, "compare_to_champion", return_value={"status": "challenger_significantly_worse", "n_new": 50}):
            self.reg.promote(self.reg.save(bundle, meta), "seed champion")
            champ = self.reg.current_version()
            d = self._retrain()
        self.assertEqual(d["status"], "kept_champion")
        self.assertEqual(self.reg.current_version(), champ)

    def test_sanity_gate_runs_on_recent_window(self):
        g = PR.sanity_gate(FEATS, window=100, min_train=100)
        self.assertGreater(g["n"], 20)
        self.assertIn("bootstrap_vs_baseline", g)
        self.assertLessEqual(g["window_last"], LAST)


class TestPredictionAndRisk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle, cls.meta = PR.train_bundle(FEATS, SEL, require_lock=False)
        cls.fx = fixture_features(STATE, "t1", "t2", "2026-12-05")
        cls.pred = predict_fixture(cls.bundle, cls.fx, REL)

    def test_outcome_and_goal_markets(self):
        o = self.pred["outcome"]
        self.assertAlmostEqual(sum(o["primary"].values()), 1.0)
        self.assertAlmostEqual(sum(o["dixon_coles"].values()), 1.0)
        sl = self.pred["scorelines"]
        self.assertTrue(sl.probability.is_monotonic_decreasing)
        self.assertLessEqual(sl.probability.sum(), 1.0)
        gm = self.pred["goal_markets"]
        self.assertGreater(gm["over_1.5"]["p"], gm["over_2.5"]["p"])
        self.assertGreater(gm["over_2.5"]["p"], gm["over_3.5"]["p"])
        self.assertTrue(all(v["reliability"] == "none" for v in gm.values()))

    def test_counts_intervals_and_threshold_monotonicity(self):
        self.assertEqual(set(self.pred["counts"]), set(SEL["counts"]))
        for target, entry in self.pred["counts"].items():
            for side, e in entry.items():
                self.assertGreaterEqual(e["lo"], 0)
                self.assertLessEqual(e["lo"], e["hi"])      # discrete quantiles need not bracket a small mean
                self.assertIn(e["reliability"], REL["_labels"])
            overs = list(entry["total"]["over"].values())
            self.assertTrue(all(a >= b for a, b in zip(overs, overs[1:])), target)
        self.assertEqual(self.pred["counts"]["corners"]["total"]["reliability"], "none")
        self.assertEqual(self.pred["counts"]["shots"]["home"]["reliability"], "supported")

    def test_risk_indicators_are_explained(self):
        r = risk.assess_uncertainty(self.fx, list(self.pred["outcome"]["primary"].values()),
                                    list(self.pred["outcome"]["dixon_coles"].values()), WIDE, self.meta)
        self.assertEqual({i["key"] for i in r["indicators"]}, {"history", "disagreement", "completeness", "drift", "stale", "reliability"})
        self.assertTrue(all(i["why"] and i["status"] in ("ok", "warn", "bad") for i in r["indicators"]))
        self.assertIn(r["overall"], {"ok", "warn", "insufficient"})

    def test_unknown_team_is_unpredictable_and_flagged_insufficient(self):
        fx = fixture_features(STATE, "t1", "brand new fc", "2026-12-05")
        with self.assertRaises(PredictionUnavailable):              # no history -> no forecast, not a fake one
            predict_fixture(self.bundle, fx, REL)
        r = risk.assess_uncertainty(fx, [0.5, 0.3, 0.2], [0.5, 0.3, 0.2], WIDE, self.meta)
        self.assertEqual(r["overall"], "insufficient")
        self.assertEqual(r["message"], risk.INSUFFICIENT_MSG)

    def test_team_with_few_matches_is_flagged_insufficient(self):
        fx = self.fx.copy()
        fx["a_n_prior"] = 3
        r = risk.assess_uncertainty(fx, [0.5, 0.3, 0.2], [0.5, 0.3, 0.2], WIDE, self.meta)
        self.assertEqual(r["overall"], "insufficient")

    def test_disagreement_thresholds(self):
        base = [0.5, 0.3, 0.2]
        for shift, expected in ((0.0, "ok"), (0.08, "warn"), (0.15, "bad")):
            r = risk.assess_uncertainty(self.fx, base, [0.5 - shift, 0.3 + shift, 0.2], WIDE, self.meta)
            self.assertEqual(next(i for i in r["indicators"] if i["key"] == "disagreement")["status"], expected)

    def test_incomplete_features_raise_clear_error(self):
        fx = self.fx.copy()
        fx[self.bundle["logreg"].features] = np.nan
        with self.assertRaises(PredictionUnavailable):
            predict_fixture(self.bundle, fx, REL)

    def test_drift_none_when_little_data(self):
        self.assertIsNone(risk.league_drift(WIDE.head(30), self.meta))


if __name__ == "__main__":
    unittest.main()
