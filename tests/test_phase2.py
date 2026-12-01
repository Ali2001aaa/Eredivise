"""Phase 2 tests. Data is SYNTHETIC (tests/synth.py); results here say nothing about real model quality."""
import math
import unittest

import numpy as np
import pandas as pd

from src.evaluation import backtesting as bt
from src.evaluation import metrics as M
from src.features import pre_match as F
from src.models import baselines as B
from tests.synth import synthetic_wide

WIDE = synthetic_wide()
FEATS = F.build_features(WIDE)
FCOLS = F.feature_columns(FEATS)


def same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.allclose(a, b, equal_nan=True, rtol=1e-9, atol=1e-9)


class TestNoLeakage(unittest.TestCase):
    def test_features_depend_only_on_strictly_earlier_days(self):
        """Rebuild with ONLY earlier days plus the target match with its result blanked."""
        rng = np.random.default_rng(0)
        sample = list(rng.choice(len(WIDE), size=25, replace=False))
        first_of_season = [WIDE[WIDE.season == s].sort_values("date_utc").index[0] for s in WIDE.season.unique()]
        for idx in sample + first_of_season:
            row = WIDE.loc[idx]
            day = row.date_utc[:10]
            past = WIDE[WIDE.date_utc.str[:10] < day]
            target = WIDE.loc[[idx]].copy()
            target["match_status"] = "SCHEDULED"
            for c in [c for c in target.columns if c.startswith(("home_", "away_")) and c not in ("home_team_id", "away_team_id")]:
                if target[c].dtype.kind in "fiu":
                    target[c] = np.nan
            small = F.build_features(pd.concat([past, target]))
            a = FEATS[FEATS.match_id == row.match_id][FCOLS].iloc[0]
            b = small[small.match_id == row.match_id][FCOLS].iloc[0]
            self.assertTrue(same(a, b), f"leak for {row.match_id}: {list(a.index[~np.isclose(a.astype(float), b.astype(float), equal_nan=True)])}")

    def test_changing_a_future_match_changes_no_earlier_feature(self):
        w2 = WIDE.copy()
        last = w2.sort_values("date_utc").index[-1]
        for c in ("home_goals", "away_goals", "home_corners", "away_corners", "home_shots"):
            w2.loc[last, c] = 50
        f2 = F.build_features(w2)
        before = FEATS[FEATS.match_id != WIDE.loc[last, "match_id"]].sort_values("match_id")
        after = f2[f2.match_id != WIDE.loc[last, "match_id"]].sort_values("match_id")
        self.assertTrue(same(before[FCOLS], after[FCOLS]))

    def test_scheduled_matches_get_features_but_do_not_update_history(self):
        w = WIDE.copy()
        w.loc[w.index[-1], "match_status"] = "SCHEDULED"
        f = F.build_features(w)
        self.assertEqual(len(f), len(WIDE))
        self.assertTrue(math.isnan(f.sort_values("date_utc").iloc[-1]["y_home_goals"]))


class TestFeatureValues(unittest.TestCase):
    def test_first_ever_matches_have_no_history_and_nan_league_priors(self):
        first = FEATS.sort_values("date_utc").iloc[0]
        self.assertEqual(first.h_n_prior, 0)
        self.assertTrue(math.isnan(first.h_gf_w5))
        self.assertTrue(math.isnan(first.h_rest_days))
        self.assertEqual(first.h_elo, F.ELO_START)

    def test_promoted_team_gets_league_mean_and_lower_elo(self):
        mine = FEATS[(FEATS.home == "new") | (FEATS.away == "new")].sort_values("date_utc").iloc[0]
        p = "h" if mine.home == "new" else "a"           # NEW's very first match, whichever side it played
        self.assertEqual(mine[f"{p}_n_prior"], 0)
        prior = WIDE[(WIDE.date_utc.str[:10] < mine.date_utc[:10]) & (WIDE.match_status == "FINISHED")]
        league_gf = (prior.home_goals.sum() + prior.away_goals.sum()) / (2 * len(prior))
        self.assertAlmostEqual(mine[f"{p}_gf_w5"], league_gf, places=9)  # zero history -> exactly the league prior
        self.assertEqual(mine[f"{p}_elo"], F.ELO_NEW)

    def test_shrinkage_pulls_small_samples_toward_league_mean(self):
        self.assertAlmostEqual(F._shrunk([6.0], 2.0, 3.0), (6 + 6) / 4)
        self.assertAlmostEqual(F._shrunk([], 2.0, 3.0), 2.0)
        self.assertAlmostEqual(F._shrunk([float("nan")], 2.0, 3.0), 2.0)

    def test_schema_and_no_inf(self):
        for c in ("h_gf_ewm", "a_corners_venue10", "d_elo", "h2h_gd", "h_win_w10", "h_congestion14"):
            self.assertIn(c, FEATS.columns)
        self.assertFalse(np.isinf(FEATS[FCOLS].to_numpy(float)).any())
        self.assertEqual(F.FEATURE_SCHEMA_VERSION, "1.0")
        self.assertFalse(any(c.startswith("y_") for c in FCOLS))

    def test_win_draw_loss_rates_sum_to_one(self):
        s = FEATS[["h_win_w10", "h_draw_w10", "h_loss_w10"]].sum(axis=1, skipna=False).dropna()
        self.assertTrue(np.allclose(s, 1.0))

    def test_rest_days_capped(self):
        self.assertLessEqual(FEATS.h_rest_days.max(), F.REST_CAP_DAYS)


class TestSplitGuards(unittest.TestCase):
    def test_held_out_seasons_are_locked(self):
        with self.assertRaises(ValueError):
            bt.split_chronological(FEATS, ["2021/22"], "2025/26")
        with self.assertRaises(ValueError):
            bt.split_chronological(FEATS, ["2021/22", "2026/27"], "2024/25")

    def test_split_is_chronological_and_burn_in_reported(self):
        train, valid, excluded = bt.split_chronological(FEATS, ["2021/22", "2022/23", "2023/24"], "2024/25")
        self.assertLess(train.date_utc.max(), valid.date_utc.min())
        self.assertTrue((train.h_n_prior >= bt.MIN_HISTORY).all())
        self.assertGreater(excluded.loc["2021/22", "excluded_insufficient_history"], 0)


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.valid, _ = bt.split_chronological(FEATS, ["2021/22", "2022/23", "2023/24"], "2024/25")

    def test_outcome_probabilities_sum_to_one(self):
        res, probas = bt.evaluate_outcome(self.train, self.valid)
        self.assertEqual(len(res), 5)
        for name, p in probas.items():
            self.assertTrue(np.allclose(p.sum(axis=1), 1.0), name)
            self.assertTrue((p >= 0).all(), name)

    def test_scoreline_matrix_and_markets_consistent(self):
        m = B.scoreline_matrix(np.array([1.5, 0.4]), np.array([1.1, 2.2]))
        self.assertTrue(np.allclose(m.sum(axis=(1, 2)), 1.0))
        mk = B.derived_markets(m)
        self.assertTrue(np.allclose(mk[["p_home", "p_draw", "p_away"]].sum(axis=1), 1.0))
        self.assertTrue((mk.p_over_1_5 if "p_over_1_5" in mk else mk["p_over_1.5"] >= mk["p_over_2.5"]).all())

    def test_count_baselines_run_for_all_targets(self):
        res = bt.evaluate_counts(self.train, self.valid)
        self.assertEqual(set(res.target), set(B.COUNT_TARGETS))
        self.assertTrue(np.isfinite(res[["mae", "rmse", "poisson_log_score"]].to_numpy()).all())

    def test_goal_markets_run(self):
        res = bt.evaluate_goal_markets(self.train, self.valid)
        self.assertEqual(set(res.market), {"over_1.5", "over_2.5", "over_3.5", "btts"})
        self.assertTrue(np.isfinite(res.log_loss).all())


class TestMetrics(unittest.TestCase):
    def test_log_loss_and_brier_reference_values(self):
        y = ["H", "D", "A"]
        uniform = np.full((3, 3), 1 / 3)
        self.assertAlmostEqual(M.log_loss_multiclass(y, uniform), math.log(3), places=9)
        self.assertAlmostEqual(M.brier_multiclass(y, uniform), 2 / 3, places=9)
        perfect = np.eye(3)
        self.assertAlmostEqual(M.brier_multiclass(y, perfect), 0.0)
        self.assertLess(M.log_loss_multiclass(y, perfect), 1e-9)

    def test_poisson_coverage_near_nominal_on_poisson_data(self):
        rng = np.random.default_rng(1)
        mu = np.full(20000, 3.0)
        cov = M.poisson_interval_coverage(rng.poisson(mu), mu, 0.8)
        self.assertGreaterEqual(cov, 0.8)  # discrete intervals over-cover slightly
        self.assertLess(cov, 0.95)

    def test_calibration_table_columns(self):
        rng = np.random.default_rng(2)
        p = rng.random(500)
        t = M.calibration_table(rng.random(500) < p, p)
        self.assertEqual(list(t.columns), ["n", "mean_predicted", "observed", "gap"])
        self.assertEqual(t.n.sum(), 500)


if __name__ == "__main__":
    unittest.main()
