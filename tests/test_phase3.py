"""Phase 3 tests. Data is SYNTHETIC (tests/synth.py or generated inline); they verify logic, not real quality."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.odds import ODDS_TRIPLES, implied_probabilities, parse_odds
from src.evaluation import backtesting as bt
from src.evaluation import metrics as M
from src.evaluation import phase3 as P
from src.evaluation.importance import permutation_importance_logloss
from src.evaluation.walk_forward import eligible_pool, make_blocks, walk_forward
from src.features.pre_match import build_features, feature_columns
from src.models import counts_advanced as C
from src.models.calibration import MulticlassCalibrator
from src.models.dixon_coles import DixonColes
from tests.synth import SEASONS, raw_file, synthetic_wide

WIDE = synthetic_wide(["2020/21"] + SEASONS)      # 2020/21 is a configured warm-up season
FEATS = build_features(WIDE)
WCOLS = C.advanced_feature_columns(feature_columns(FEATS))
EVAL = ["2023/24", "2024/25"]


class TestWalkForward(unittest.TestCase):
    def test_blocks_cover_all_days_without_overlap(self):
        d = pd.Series(["2024-08-14T15:00:00Z", "2024-09-20T15:00:00Z", "2024-12-01T15:00:00Z"])
        blocks = make_blocks(d, 28)
        self.assertEqual(blocks[0][0], "2024-08-14")
        for (s1, e1), (s2, e2) in zip(blocks, blocks[1:]):
            self.assertEqual(e1, s2)
        self.assertGreater(blocks[-1][1], "2024-12-01")

    def test_training_strictly_earlier_and_excludes_locked_seasons(self):
        seen = []

        def fp(train, block):
            seen.append((train["date_utc"].max(), block["date_utc"].min(), set(train["season"])))
            return pd.DataFrame({"x": np.arange(len(block))})
        out = walk_forward(FEATS, EVAL, {"m": fp}, 28, min_train=40)["m"]
        self.assertGreater(len(seen), 5)
        self.assertGreater(len(set(b for _, b, _ in seen)), 5)
        for tmax, bmin, seasons in seen:
            self.assertLess(tmax, bmin)
            self.assertNotIn("2020/21", seasons)             # warm-up never trains
            self.assertTrue(seasons <= set(SEASONS))
        evalrows = eligible_pool(FEATS)
        evalrows = evalrows[evalrows.season.isin(EVAL)]
        self.assertEqual(sorted(out.index), sorted(evalrows.index))   # every eval row predicted exactly once

    def test_locked_seasons_rejected(self):
        for bad in (["2025/26"], ["2026/27"], ["2020/21"]):
            with self.assertRaises(ValueError):
                walk_forward(FEATS, bad, {"m": lambda t, b: pd.DataFrame(index=range(len(b)))})

    def test_warmup_season_guard_in_split(self):
        with self.assertRaises(ValueError):
            bt.split_chronological(FEATS, ["2020/21", "2021/22"], "2022/23")

    def test_warmup_gives_history_to_first_training_season(self):
        first = FEATS[FEATS.season == "2021/22"].sort_values("date_utc").iloc[0]
        self.assertGreater(first.h_n_prior, 0)               # history came from warm-up
        self.assertNotEqual(first.h_gf_w5, FEATS.sort_values("date_utc").iloc[0].h_gf_w5)

    def test_outcome_models_end_to_end(self):
        oof = walk_forward(FEATS, EVAL, P.outcome_fit_predicts(WCOLS), 28, min_train=40)
        P.add_blend(oof, ["logreg", "dixon_coles", "hgb"])
        self.assertIn("blend_equal", oof)
        n = len(oof["logreg"])
        for name, p in oof.items():
            self.assertEqual(len(p), n, name)
            self.assertTrue(np.allclose(p[P.PROB_COLS].sum(axis=1), 1.0), name)
        summ = P.summarize_outcome(oof, FEATS)
        self.assertTrue({"ALL", "2023/24", "2024/25"} <= set(summ.season))
        boot = P.bootstrap_vs_references(oof, FEATS)
        self.assertTrue({"mean_diff", "ci_low", "ci_high"} <= set(boot.columns))

    def test_goal_markets_end_to_end(self):
        mk = walk_forward(FEATS, EVAL, P.market_fit_predicts(), 28, min_train=40)
        s = P.summarize_markets(mk, FEATS)
        self.assertEqual(set(s.model), {"base_rate", "poisson_glm", "dixon_coles"})
        self.assertTrue(((s.log_loss > 0) & np.isfinite(s.log_loss)).all())


class TestDixonColes(unittest.TestCase):
    def test_recovers_true_strengths_and_home_advantage(self):
        rng = np.random.default_rng(7)
        teams = [f"t{i}" for i in range(8)]
        att, dfn = rng.normal(0, .3, 8), rng.normal(0, .3, 8)
        rows = []
        for r in range(60):
            for i in range(8):
                for j in range(8):
                    if i != j and rng.random() < .15:
                        hg = rng.poisson(np.exp(.1 + .25 + att[i] + dfn[j]))
                        ag = rng.poisson(np.exp(.1 + att[j] + dfn[i]))
                        rows.append((f"2022-{1 + r % 12:02d}-{1 + r % 28:02d}T15:00:00Z", teams[i], teams[j], hg, ag))
        df = pd.DataFrame(rows, columns=["date_utc", "home", "away", "y_home_goals", "y_away_goals"])
        m = DixonColes(half_life_days=1e9, ridge=0.1).fit(df)
        est_att = np.array([m.att[m.idx[t]] for t in teams])
        est_dfn = np.array([m.dfn[m.idx[t]] for t in teams])
        self.assertTrue(m.converged)
        self.assertGreater(np.corrcoef(est_att, att - att.mean())[0, 1], 0.9)
        self.assertGreater(np.corrcoef(est_dfn, dfn - dfn.mean())[0, 1], 0.9)
        self.assertAlmostEqual(m.gamma, 0.25, delta=0.1)

    def test_probabilities_valid_and_unseen_team_handled(self):
        pool = eligible_pool(FEATS)
        tr = pool[pool.season.isin(["2021/22", "2022/23"])]
        m = DixonColes().fit(tr)
        te = pool[pool.season == "2023/24"].copy()
        te.loc[te.index[0], "home"] = "brand new fc"
        p = m.predict_proba(te)
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0))
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(m.n_unseen_last_predict, 1)
        self.assertGreaterEqual(m.rho, -0.3); self.assertLessEqual(m.rho, 0.3)
        mk = m.predict_markets(te)
        self.assertTrue((mk["p_over_1.5"] >= mk["p_over_2.5"]).all())


class TestCountsAdvanced(unittest.TestCase):
    def test_alpha_mle_recovers_dispersion(self):
        rng = np.random.default_rng(3)
        mu = rng.uniform(2, 8, 20000)
        alpha = 0.5
        n = 1 / alpha
        y = rng.negative_binomial(n, n / (n + mu))
        self.assertAlmostEqual(C.fit_alpha_mle(y, mu), alpha, delta=0.08)
        self.assertLess(C.fit_alpha_mle(rng.poisson(mu), mu), 0.05)

    def test_nb_pmf_normalised(self):
        k = np.arange(0, 400)
        self.assertAlmostEqual(float(np.exp(C.nb_logpmf(k, 6.0, 0.4)).sum()), 1.0, places=6)

    def test_nb_beats_poisson_on_overdispersed_counts(self):
        rng = np.random.default_rng(4)
        mu = np.full(5000, 5.0); n = 1 / 0.5
        y = rng.negative_binomial(n, n / (n + mu))
        po = M.count_metrics_dist(y, mu, 0, "poisson")
        nb = M.count_metrics_dist(y, mu, 0.5, "nb")
        self.assertGreater(nb["log_score"], po["log_score"])
        self.assertLess(abs(nb["coverage_80"] - 0.8), abs(po["coverage_80"] - 0.8) + 0.05)

    def test_count_model_variants_fit_and_predict(self):
        pool = eligible_pool(FEATS)
        tr, te = pool[pool.season.isin(["2021/22", "2022/23"])], pool[pool.season == "2023/24"]
        for model in (C.CountModel("c", C.constant_factory(), "poisson", "const"),
                      C.CountModel("g", C.poisson_glm_factory(), "nb", "glm"),
                      C.CountModel("h", C.hgb_poisson_factory(), "nb", "wide", WCOLS)):
            model.fit(tr, "corners")
            mu = model.predict(te)
            for side in ("home", "away", "total"):
                self.assertEqual(len(mu[side]), len(te))
                self.assertTrue((mu[side] > 0).all())
            self.assertEqual(model.alpha["home"] == 0.0, model.dist == "poisson")

    def test_evaluate_counts_walk_forward(self):
        specs = {k: v for k, v in P.count_specs(WCOLS).items() if k != "hgb_nb"}
        res = P.evaluate_counts_walk_forward(FEATS, EVAL, specs, ["corners", "red_cards"], step_days=56, min_train=40)
        self.assertEqual(set(res.side), {"home", "away", "total"})
        self.assertTrue(np.isfinite(res[["mae", "rmse", "log_score"]].to_numpy()).all())
        self.assertIn("glm_nb", set(res.model))

    def test_catboost_factories_fail_clearly_when_missing(self):
        if C.HAS_CATBOOST:
            self.skipTest("catboost installed")
        with self.assertRaises(RuntimeError):
            C.catboost_classifier_factory()


class TestCalibrationAndStats(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        true = rng.dirichlet([4, 2, 3], 3000)
        self.y = np.array([rng.choice(["H", "D", "A"], p=p) for p in true])
        sharp = true ** 2.0
        self.over = sharp / sharp.sum(1, keepdims=True)           # deliberately overconfident

    def test_temperature_scaling_fixes_overconfidence(self):
        cal = MulticlassCalibrator("temperature").fit(self.over[:1500], self.y[:1500])
        self.assertGreater(cal.T, 1.2)
        before = M.log_loss_multiclass(self.y[1500:], self.over[1500:])
        after = M.log_loss_multiclass(self.y[1500:], cal.transform(self.over[1500:]))
        self.assertLess(after, before)

    def test_all_methods_return_valid_probabilities(self):
        for method in ("none", "temperature", "platt", "isotonic"):
            p = MulticlassCalibrator(method).fit(self.over[:1500], self.y[:1500]).transform(self.over[1500:])
            self.assertTrue(np.allclose(p.sum(axis=1), 1.0), method)
            self.assertTrue(((p >= 0) & (p <= 1)).all(), method)

    def test_calibration_experiment_uses_separate_fit_and_test_seasons(self):
        seasons = pd.Series(["A"] * 1500 + ["B"] * 1500)
        df, _ = P.calibration_experiment(pd.DataFrame(self.over, columns=P.PROB_COLS), pd.Series(self.y), seasons, "A", "B")
        self.assertTrue((df.n_fit == 1500).all() and (df.n_test == 1500).all())
        self.assertLess(df.set_index("method").loc["temperature", "log_loss"], df.set_index("method").loc["none", "log_loss"])

    def test_paired_bootstrap(self):
        rng = np.random.default_rng(6)
        a = rng.normal(1.0, .3, 400)
        same = M.paired_bootstrap(a, a)
        self.assertEqual(same["mean_diff"], 0.0)
        better = M.paired_bootstrap(a - 0.1, a + rng.normal(0, .05, 400))
        self.assertLess(better["ci_high"], 0)
        noise = M.paired_bootstrap(a, a + rng.normal(0, .3, 400))
        self.assertLess(noise["ci_low"], 0); self.assertGreater(noise["ci_high"], 0)

    def test_permutation_importance_ranks_signal_above_noise(self):
        rng = np.random.default_rng(8)
        n = 600
        X = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n)})
        p_h = 1 / (1 + np.exp(-2 * X.signal))
        y = np.where(rng.random(n) < p_h, "H", "A")

        def predict(df):
            ph = 1 / (1 + np.exp(-2 * df["signal"].to_numpy()))
            return np.column_stack([ph * .9, np.full(len(df), .1), (1 - ph) * .9])
        imp = permutation_importance_logloss(predict, X, y, ["signal", "noise"], n_repeats=5)
        self.assertEqual(imp.iloc[0].feature, "signal")
        self.assertAlmostEqual(imp.set_index("feature").loc["noise", "importance"], 0.0, delta=0.02)


class TestOdds(unittest.TestCase):
    def test_implied_probabilities_and_overround(self):
        p, over = implied_probabilities([2.0], [3.5], [4.0])
        self.assertAlmostEqual(over[0], 0.5 + 1 / 3.5 + 0.25 - 1, places=9)
        self.assertAlmostEqual(float(p.sum()), 1.0)
        self.assertAlmostEqual(p[0, 0], 0.5 / (0.5 + 1 / 3.5 + 0.25), places=9)

    def test_parse_odds_ids_match_database_ids_and_prefers_closing(self):
        raw = raw_file("2022/23", 101).df.copy()
        n = len(raw)
        raw["B365H"], raw["B365D"], raw["B365A"] = "2.0", "3.4", "3.6"
        raw["PSCH"], raw["PSCD"], raw["PSCA"] = "1.9", "3.5", "4.0"
        odds, triple = parse_odds(raw, "2022/23", aliases={})
        self.assertEqual(triple, ODDS_TRIPLES[0])
        self.assertEqual(len(odds), n)
        self.assertTrue(set(odds.match_id) <= set(FEATS.match_id))
        self.assertTrue((odds.odds_h == 1.9).all())

    def test_parse_odds_without_odds_columns_returns_none(self):
        self.assertEqual(parse_odds(raw_file("2022/23", 101).df, "2022/23", aliases={}), (None, None))

    def test_auto_prefers_the_better_covered_source_and_named_source_is_respected(self):
        raw = raw_file("2022/23", 101).df.copy()
        n = len(raw)
        raw["PSCH"], raw["PSCD"], raw["PSCA"] = "1.9", "3.5", "4.0"
        raw.loc[n // 2:, ["PSCH", "PSCD", "PSCA"]] = np.nan                  # Pinnacle closing missing for half the season
        raw["AvgCH"], raw["AvgCD"], raw["AvgCA"] = "1.95", "3.4", "3.9"
        auto, triple = parse_odds(raw, "2022/23", aliases={})
        self.assertEqual(triple, ("AvgCH", "AvgCD", "AvgCA"))
        self.assertEqual(int(auto[["odds_h", "odds_d", "odds_a"]].notna().all(axis=1).sum()), n)
        psc, t2 = parse_odds(raw, "2022/23", aliases={}, source="pinnacle_closing")
        self.assertEqual(t2, ("PSCH", "PSCD", "PSCA"))
        self.assertEqual(int(psc[["odds_h", "odds_d", "odds_a"]].notna().all(axis=1).sum()), n // 2)
        self.assertEqual(parse_odds(raw, "2022/23", aliases={}, source="bet365_closing"), (None, None))

    def test_load_odds_reports_coverage(self):
        import tempfile
        from src.data.odds import load_odds
        tmp = Path(tempfile.mkdtemp()) / "football_data_co_uk"
        tmp.mkdir()
        raw = raw_file("2022/23", 101).df.copy()
        raw["AvgCH"], raw["AvgCD"], raw["AvgCA"] = "1.95", "3.4", "3.9"
        raw.to_csv(tmp / "N1_2223_2026-01-01T000000Z.csv", index=False)
        odds, used = load_odds(tmp.parent, ["2022/23", "2021/22"], source="market_avg_closing")
        self.assertIn(f"({len(raw)}/{len(raw)} matches)", used["2022/23"])
        self.assertEqual(used["2021/22"], "no raw file")
        self.assertEqual(len(odds), len(raw))

    def test_invalid_odds_become_nan(self):
        raw = raw_file("2022/23", 101).df.copy()
        raw["PSCH"], raw["PSCD"], raw["PSCA"] = "0.5", "3.5", "x"
        odds, _ = parse_odds(raw, "2022/23", aliases={})
        self.assertTrue(odds.odds_h.isna().all() and odds.odds_a.isna().all())

    def test_evaluate_vs_market_runs(self):
        oof = walk_forward(FEATS, EVAL, {"logreg": P.outcome_fit_predicts(WCOLS)["logreg"]}, 28, min_train=40)
        ids = FEATS.loc[oof["logreg"].index, "match_id"].to_numpy()
        rng = np.random.default_rng(9)
        odds = pd.DataFrame({"match_id": ids, "odds_h": rng.uniform(1.5, 3, len(ids)),
                             "odds_d": rng.uniform(3, 4, len(ids)), "odds_a": rng.uniform(2, 6, len(ids))})
        res = P.evaluate_vs_market(oof, FEATS, odds)
        self.assertEqual(len(res), 1)
        self.assertTrue({"model_log_loss", "market_log_loss", "ci_low", "ci_high", "avg_overround"} <= set(res.columns))
        self.assertTrue(P.evaluate_vs_market(oof, FEATS, pd.DataFrame()).empty)


if __name__ == "__main__":
    unittest.main()
