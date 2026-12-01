"""UI tests: pure view helpers + page scripts executed against a fake Streamlit (synthetic data only)."""
import json
import runpy
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from config import settings
from src.data import database as db
from src.data.ingestion import ingest
from src.evaluation import risk
from src.features.pre_match import build_state
from src.models import production as PR
from src.models.registry import ModelRegistry
from src.prediction.pre_match import load_reliability, predict_fixture
from src.features.pre_match import fixture_features
from src.ui import views
from tests.fake_streamlit import FakeSt, StopPage, install
from tests.synth import SEASONS, raw_file

ROOT = Path(__file__).resolve().parents[1]
ALL = ["2020/21"] + SEASONS + ["2025/26", "2026/27"]
REL = load_reliability()
SEL = json.loads((ROOT / "config" / "final_selection.json").read_text())


def make_env():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "processed").mkdir()
    conn = db.connect(tmp / "processed" / "eredivisie.db")
    db.init_db(conn)
    for i, s in enumerate(ALL):
        ingest(conn, raw_file(s, 100 + i), "synth", aliases={})
    conn.close()
    (tmp / "models").mkdir()
    return tmp


ENV = make_env()
ADMIN = {"Режим администратора": True}


def run_page(path, overrides=None, db_dir=ENV, artifacts=None, models_dir=None):
    fake = FakeSt(overrides)
    install(fake)
    patches = [mock.patch.object(settings, "DB_PATH", db_dir / "processed" / "eredivisie.db"),
               mock.patch.object(settings, "ARTIFACTS_DIR", artifacts or (db_dir / "models" / "artifacts")),
               mock.patch.object(settings, "MODELS_DIR", models_dir or (db_dir / "models")),
               mock.patch.object(settings, "DATA_RAW", db_dir / "raw")]
    for p in patches:
        p.start()
    stopped = False
    try:
        runpy.run_path(str(ROOT / path), run_name="__main__")
    except StopPage:
        stopped = True
    finally:
        for p in patches:
            p.stop()
    return fake, stopped


def trained_registry(env=ENV):
    """Registry with one promoted production model (synthetic)."""
    from src.data.validation import load_wide
    from src.features.pre_match import build_features
    conn = db.connect(env / "processed" / "eredivisie.db")
    feats = build_features(load_wide(conn)); conn.close()
    reg = ModelRegistry(env / "models" / "artifacts")
    bundle, meta = PR.train_bundle(feats, SEL, require_lock=False)
    v = reg.save(bundle, meta)
    reg.promote(v, "test")
    return reg


class TestViews(unittest.TestCase):
    def test_labels_and_formatting(self):
        self.assertEqual(views.team_label("psv eindhoven"), "PSV Eindhoven")
        self.assertEqual(views.team_label("go ahead eagles"), "Go Ahead Eagles")
        self.assertEqual(views.fmt_pct(pd.DataFrame({"a": [0.1234]}), ["a"]).a.iloc[0], "12.3%")
        self.assertEqual(len(views.reliability_overview(REL)), 1 + 7 + 4)

    def test_prediction_tables(self):
        from tests.test_phase4_core import FEATS, STATE, WIDE, PR as _PR
        bundle, meta = _PR.train_bundle(FEATS, SEL, require_lock=False)
        pred = predict_fixture(bundle, fixture_features(STATE, "t1", "t2", "2026-12-05"), REL)
        self.assertEqual(len(views.outcome_table(pred)), 2)
        self.assertEqual(len(views.goal_markets_table(pred, REL)), 4)
        ct = views.counts_table(pred, REL)
        self.assertEqual(set(ct["Сторона"]), {"хозяева", "гости", "всего"})
        self.assertTrue(ct["Проверка"].str.contains("проверено|слабый сигнал|эффект мал|не лучше").all())
        self.assertIn("Угловые", views.over_tables(pred, REL))
        a = risk.assess_uncertainty(fixture_features(STATE, "t1", "t2", "2026-12-05"), [.4, .3, .3], [.4, .3, .3], WIDE, meta)
        self.assertEqual(set(views.indicator_table(a).columns), {"", "Индикатор", "Значение", "Почему важно"})

    def test_performance_by_group_sample_sizes_and_baseline(self):
        from tests.test_phase4_core import FEATS
        f = FEATS[FEATS.y_result.notna()].tail(60)
        rng = np.random.default_rng(1)
        rows = []
        for model in ("logreg", "league_frequency"):
            p = rng.dirichlet([3, 2, 3], len(f)) if model == "logreg" else np.tile([.45, .25, .30], (len(f), 1))
            rows.append(pd.DataFrame({"match_id": f.match_id.to_numpy(), "model": model, "p_H": p[:, 0], "p_D": p[:, 1], "p_A": p[:, 2]}))
        oof = pd.concat(rows)
        by_season = views.performance_by_group(oof, FEATS, "logreg", "season")
        self.assertEqual(by_season.n.sum(), 60)
        self.assertIn("baseline_log_loss", by_season.columns)
        by_team = views.performance_by_group(oof, FEATS, "logreg", "team")
        self.assertEqual(by_team.n.sum(), 120)                       # every match counts for both teams
        self.assertTrue(by_team.small_sample.all())                  # <20 matches each
        self.assertTrue(views.performance_by_group(oof, FEATS, "nonexistent", "season").empty)


class TestUserFacingViews(unittest.TestCase):
    def _assess(self, status_by_key, overall):
        det = {"history": {"home": 3, "away": 40, "min": 3}, "disagreement": {"max_diff": 0.13}, "completeness": {"home": 1.0, "away": .5},
               "drift": {"recent_mean": 3.85, "train_mean": 3.12, "z": 2.5}, "stale": {"n": 40}, "reliability": {"label": "supported"}}
        return {"overall": overall, "message": "", "indicators": [
            {"key": k, "indicator": k, "value": "v", "status": status_by_key.get(k, "ok"), "why": "w", "detail": det[k]} for k in det]}

    def test_reasons_are_plain_russian_and_only_for_non_green(self):
        a = self._assess({"history": "bad", "disagreement": "warn", "drift": "warn", "stale": "warn"}, "insufficient")
        head, bullets = views.user_reliability(a)
        self.assertIn("не следует", head)
        self.assertEqual(len(bullets), 4)
        self.assertTrue(any("новичок" in b for b in bullets))
        self.assertTrue(any("13%" in b for b in bullets))
        self.assertTrue(any("больше обычного" in b and "3.85" in b for b in bullets))
        self.assertEqual(views.user_reliability(self._assess({}, "ok"))[1], [])
        self.assertIn("🟢", views.user_reliability(self._assess({}, "ok"))[0])

    def test_russian_reliability_table_has_no_english_jargon(self):
        t = views.reliability_table_ru(self._assess({"drift": "warn"}, "warn"), REL)
        self.assertEqual(list(t.columns), ["", "Показатель", "Значение", "Что это значит"])
        self.assertEqual(len(t), 6)
        text = " ".join(t.astype(str).to_numpy().ravel())
        for bad in ("heuristic", "logreg", "Dixon", "Elo", "z="):
            self.assertNotIn(bad, text)

    def test_trust_summary_groups_by_label(self):
        ts = views.trust_summary(REL)
        self.assertIn("исход матча (1X2)", ts["supported"])
        self.assertTrue(any(x.startswith("удары (хозяева, гости)") for x in ts["supported"]))
        self.assertTrue(any("всего" in x and x.startswith("удары") for x in ts["none"]))
        self.assertTrue(any("фолы" in x for x in ts["suggestive"]))
        self.assertIn("тоталы голов и «обе забьют»", ts["none"])

    def test_validation_summaries_from_reports(self):
        fo = pd.DataFrame({"model": ["logreg", "league_frequency"], "n": [301, 301], "accuracy": [.498, .4485], "log_loss": [.9855, 1.0724]})
        s_ = views.outcome_validation_summary(fo)
        self.assertEqual((s_["n"], round(s_["accuracy"], 3)), (301, 0.498))
        self.assertIsNone(views.outcome_validation_summary(None))
        fc = pd.DataFrame({"target": ["shots"] * 2, "side": ["home"] * 2, "model": ["glm_nb", "league_mean_poisson"],
                           "role": ["chosen", "reference"], "mae": [3.91, 4.54]})
        t = views.counts_validation_table(fc, REL)
        self.assertEqual(t["Улучшение"].iloc[0], "+14%")
        self.assertIn("проверено", t["Проверка"].iloc[0])
        self.assertIsNone(views.counts_validation_table(None, REL))


class TestPages(unittest.TestCase):
    def test_entry_page(self):
        fake, stopped = run_page("app.py")
        self.assertFalse(stopped)
        self.assertIn("не обучена", fake.text_of("warning"))
        fake_admin, _ = run_page("app.py", ADMIN)
        self.assertIn("Боевая модель", fake_admin.text_of("caption"))

    def test_missing_database_gives_actionable_message(self):
        empty = Path(tempfile.mkdtemp()); (empty / "processed").mkdir()
        fake, stopped = run_page("pages/1_Dashboard.py", db_dir=empty)
        self.assertTrue(stopped)
        self.assertIn("run_phase1", fake.text_of("error"))

    def test_dashboard_without_and_with_model(self):
        env = make_env()
        fake, stopped = run_page("pages/1_Dashboard.py", db_dir=env)
        self.assertFalse(stopped)
        self.assertIn("не обучена", fake.text_of("warning"))
        trained_registry(env)
        fake, stopped = run_page("pages/1_Dashboard.py", db_dir=env)
        metrics = {c[1][0]: c[1][1] for c in fake.names("metric")}
        self.assertNotIn("Версия", metrics)                       # technical detail hidden from regular users
        self.assertIn("Модель обновлена", metrics)
        self.assertEqual(metrics["Текущий сезон"], "2026/27")
        self.assertIn("Сыграно матчей", metrics)
        self.assertIn("Проверено", fake.text_of("markdown"))
        self.assertEqual(len(fake.names("dataframe")), 1)           # only the last-matches table (no fixtures in synthetic data)
        fake_admin, _ = run_page("pages/1_Dashboard.py", {"Режим администратора": True}, db_dir=env)
        self.assertGreater(len(fake_admin.names("dataframe")), len(fake.names("dataframe")))
        self.assertIn("Версия модели", fake_admin.text_of("caption"))

    def test_match_prediction_requires_model(self):
        fake, stopped = run_page("pages/2_Match_Prediction.py", db_dir=make_env())
        self.assertTrue(stopped)
        self.assertIn("не обучена", fake.text_of("warning"))

    def test_match_prediction_full_flow(self):
        env = make_env(); trained_registry(env)
        fake, stopped = run_page("pages/2_Match_Prediction.py", db_dir=env)
        self.assertFalse(stopped, fake.text_of("error"))
        shown = {c[1][0] for c in fake.names("metric")}
        self.assertTrue({"Победа хозяев", "Ничья", "Победа гостей"} <= shown)
        self.assertGreaterEqual(len(fake.names("plotly_chart")), 2)
        self.assertGreaterEqual(len(fake.names("dataframe")), 5)
        self.assertIn("не показано", fake.text_of("caption").lower())

    def test_same_team_and_past_date_rejected(self):
        env = make_env(); trained_registry(env)
        fake, stopped = run_page("pages/2_Match_Prediction.py", {"Гости": "new", "Хозяева": "new"}, db_dir=env)
        self.assertTrue(stopped); self.assertIn("разные команды", fake.text_of("error"))
        fake, stopped = run_page("pages/2_Match_Prediction.py", {"Дата матча": __import__("datetime").date(2026, 9, 1)}, db_dir=env)
        self.assertTrue(stopped); self.assertIn("must be after", fake.text_of("error"))

    def test_insufficient_confidence_banner_and_hidden_numbers(self):
        env = make_env(); trained_registry(env)
        bad = {"overall": "insufficient", "message": risk.INSUFFICIENT_MSG,
               "indicators": [{"key": "history", "indicator": "x", "value": "1", "status": "bad", "why": "y"}]}
        with mock.patch.object(risk, "assess_uncertainty", return_value=bad):
            fake, stopped = run_page("pages/2_Match_Prediction.py", db_dir=env)
        self.assertFalse(stopped)
        self.assertIn(risk.INSUFFICIENT_MSG, fake.text_of("error"))
        self.assertTrue(any("всё равно" in c[1][0] for c in fake.names("expander")))

    def test_model_performance_user_mode_hides_admin_tools_and_shows_summary(self):
        env = make_env()
        rep = env / "processed" / "reports"; rep.mkdir()
        pd.DataFrame({"model": ["logreg", "league_frequency"], "n": [301, 301], "accuracy": [.498, .4485],
                      "log_loss": [.9855, 1.0724]}).to_csv(rep / "final_test_outcome.csv", index=False)
        pd.DataFrame({"target": ["shots"] * 2, "side": ["home"] * 2, "model": ["glm_nb", "league_mean_poisson"],
                      "role": ["chosen", "reference"], "mae": [3.91, 4.54]}).to_csv(rep / "final_test_counts.csv", index=False)
        fake, stopped = run_page("pages/5_Model_Performance.py", db_dir=env)
        self.assertFalse(stopped)
        self.assertEqual(fake.names("tabs"), [])
        self.assertEqual(fake.names("button"), [])                  # no retrain / promote controls for regular users
        metrics = {c[1][0]: c[1][1] for c in fake.names("metric")}
        self.assertEqual(metrics["Матчей в проверке"], 301)
        self.assertIn("не показано", fake.text_of("info"))
        fake_admin, _ = run_page("pages/5_Model_Performance.py", ADMIN, db_dir=env)
        self.assertEqual(len(fake_admin.names("tabs")), 1)
        self.assertTrue(any(c[1][0] == "Обучить кандидата" for c in fake_admin.names("button")))

    def test_match_prediction_hides_technical_columns_for_regular_users(self):
        env = make_env(); trained_registry(env)
        fake, _ = run_page("pages/2_Match_Prediction.py", db_dir=env)
        tables = [c[1][0] for c in fake.names("dataframe") if hasattr(c[1][0], "columns")]
        self.assertFalse(any("Модель" in t.columns and "Ожидание" in t.columns for t in tables))
        self.assertFalse(any("Индикатор" in t.columns for t in tables))
        self.assertTrue(any("Что это значит" in t.columns for t in tables))   # plain-language reliability table
        self.assertNotIn("Версия модели", fake.text_of("caption"))
        fake_admin, _ = run_page("pages/2_Match_Prediction.py", ADMIN, db_dir=env)
        admin_tables = [c[1][0] for c in fake_admin.names("dataframe") if hasattr(c[1][0], "columns")]
        self.assertTrue(any("Модель" in t.columns and "Ожидание" in t.columns for t in admin_tables))
        self.assertIn("Версия модели", fake_admin.text_of("caption"))

    def test_model_performance_empty_then_retrain_and_promote(self):
        env = make_env()
        fake, stopped = run_page("pages/5_Model_Performance.py", ADMIN, db_dir=env)
        self.assertFalse(stopped)
        self.assertIn("Версий моделей пока нет", fake.text_of("info"))
        # retrain refused without the final-test lock
        fake, _ = run_page("pages/5_Model_Performance.py", {**ADMIN, "Обучить кандидата": True}, db_dir=env)
        self.assertIn("final_test", fake.text_of("error"))
        self.assertEqual(ModelRegistry(env / "models" / "artifacts").list_versions(), [])
        # with a lock the first model is promoted
        (env / "models" / "final_test.lock").write_text("{}")
        ok = {"passes": True, "n": 100, "logreg_log_loss": .9, "baseline_log_loss": 1.0}
        with mock.patch.object(PR, "sanity_gate", return_value=ok):
            fake, _ = run_page("pages/5_Model_Performance.py", {**ADMIN, "Обучить кандидата": True}, db_dir=env)
        reg = ModelRegistry(env / "models" / "artifacts")
        self.assertEqual(len(reg.list_versions()), 1)
        self.assertIsNotNone(reg.current_version())
        self.assertIn("first_model", fake.text_of("success"))
        # second candidate is saved but the champion stays (no new data); manual promote needs the checkbox
        with mock.patch.object(PR, "sanity_gate", return_value=ok):
            run_page("pages/5_Model_Performance.py", {**ADMIN, "Обучить кандидата": True}, db_dir=env)
        first = reg.current_version()
        self.assertEqual(len(reg.list_versions()), 2)
        other = [m["version"] for m in reg.list_versions() if m["version"] != first][0]
        run_page("pages/5_Model_Performance.py", {**ADMIN, "Версия": other, "Сделать текущей": True}, db_dir=env)
        self.assertEqual(reg.current_version(), first)               # no checkbox -> unchanged
        run_page("pages/5_Model_Performance.py", {**ADMIN, "Версия": other, "Сделать текущей": True,
                 "Понимаю, что текущая модель будет заменена этой версией": True}, db_dir=env)
        self.assertEqual(reg.current_version(), other)
        self.assertEqual(len(reg.list_versions()), 2)                # nothing deleted

    def test_model_performance_reads_reports(self):
        env = make_env()
        rep = env / "processed" / "reports"; rep.mkdir()
        from tests.test_phase4_core import FEATS
        f = FEATS[FEATS.y_result.notna()].tail(80)
        rng = np.random.default_rng(2)
        p = rng.dirichlet([3, 2, 3], len(f))
        pd.DataFrame({"match_id": f.match_id, "model": "logreg", "p_H": p[:, 0], "p_D": p[:, 1], "p_A": p[:, 2]}).to_csv(rep / "p3_oof_outcome.csv", index=False)
        pd.DataFrame({"model": ["logreg", "logreg"], "season": ["ALL", "2024/25"], "n": [80, 40], "log_loss": [.95, .96], "brier": [.56, .57], "accuracy": [.5, .5]}).to_csv(rep / "p3_outcome_summary.csv", index=False)
        fake, stopped = run_page("pages/5_Model_Performance.py", ADMIN, db_dir=env)
        self.assertFalse(stopped)
        self.assertGreaterEqual(len(fake.names("dataframe")), 3)
        fake, _ = run_page("pages/5_Model_Performance.py", {**ADMIN, "Группировка": "team"}, db_dir=env)
        self.assertGreaterEqual(len(fake.names("dataframe")), 3)


if __name__ == "__main__":
    unittest.main()
