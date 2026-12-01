"""Pages 4 (Historical Analysis), 6 (Odds Analysis), 7 (Data Management) against the fake Streamlit. SYNTHETIC data only."""
import os
import sqlite3
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.data import providers
from src.evaluation import final_test as FT
from src.evaluation import history as H
from tests.fake_streamlit import FakeSt
from tests.synth import raw_file, season_csv
from tests.test_history import FEATS, SEL, SEL_NOCB
from tests.test_ui import ADMIN, make_env, run_page, trained_registry


def env_with_history():
    env = make_env()
    reports = env / "processed" / "reports"
    lock = env / "models" / "final_test.lock"
    FT.run_predictions(FEATS, SEL_NOCB, reports, lock, min_train=40)
    hist, notes = H.build_history(FEATS, SEL, reports, lock, min_train=40)
    H.save_history(hist, reports)
    trained_registry(env)
    return env


ENVH = env_with_history()


class FakeUpload:
    def __init__(self, content, name="upload.csv"):
        self._c, self.name = content, name

    def getvalue(self):
        return self._c


class TestHistoricalPage(unittest.TestCase):
    def test_without_history_explains_how_to_build_it(self):
        fake, stopped = run_page("pages/4_Historical_Analysis.py", db_dir=make_env())
        self.assertTrue(stopped)
        self.assertIn("build_history", fake.text_of("info"))

    def test_outcome_view_and_filters(self):
        fake, stopped = run_page("pages/4_Historical_Analysis.py", db_dir=ENVH)
        self.assertFalse(stopped, fake.text_of("error"))
        metrics = {c[1][0]: c[1][1] for c in fake.names("metric")}
        self.assertIn("Точность исхода", metrics)
        self.assertGreaterEqual(len(fake.names("dataframe")), 2)
        self.assertGreaterEqual(len(fake.names("plotly_chart")), 1)
        self.assertIn("вне выборки", fake.text_of("caption"))
        fake, _ = run_page("pages/4_Historical_Analysis.py", {"Сезон": "2026/27", "Команда": "t1"}, db_dir=ENVH)
        self.assertIn("ненадёжны", fake.text_of("warning"))                    # < 30 matches -> small-sample warning

    def test_every_prediction_type_renders(self):
        for ptype, marker in (("Голы", "Средняя ошибка (MAE)"), ("Удары", "Средняя ошибка (MAE)"), ("Угловые", "Средняя ошибка (MAE)"),
                              ("Красные карточки", "Средняя ошибка (MAE)"), ("Тоталы голов и «обе забьют»", "Как часто событие происходило")):
            fake, stopped = run_page("pages/4_Historical_Analysis.py", {"Тип прогноза": ptype}, db_dir=ENVH)
            self.assertFalse(stopped, f"{ptype}: {fake.text_of('error')}")
            self.assertIn(marker, {c[1][0] for c in fake.names("metric")}, ptype)
        fake, _ = run_page("pages/4_Historical_Analysis.py", {"Тип прогноза": "Голы", "Сторона": "total"}, db_dir=ENVH)
        self.assertIn("эффект мал", fake.text_of("caption"))              # total goals: significant but small effect

    def test_empty_filter_result_is_handled(self):
        fake, stopped = run_page("pages/4_Historical_Analysis.py", {"Сезон": "1999/00"}, db_dir=ENVH)
        self.assertTrue(stopped)
        self.assertIn("Нет матчей", fake.text_of("info"))

    def test_admin_sees_sources(self):
        fake, _ = run_page("pages/4_Historical_Analysis.py", ADMIN, db_dir=ENVH)
        self.assertIn("источники", fake.text_of("caption"))


class TestOddsPage(unittest.TestCase):
    def test_requires_model(self):
        fake, stopped = run_page("pages/6_Odds_Analysis.py", db_dir=make_env())
        self.assertTrue(stopped)
        self.assertIn("не обучена", fake.text_of("warning"))

    def test_full_flow_never_recommends_and_explains_basis(self):
        fake, stopped = run_page("pages/6_Odds_Analysis.py", db_dir=ENVH)
        self.assertFalse(stopped, fake.text_of("error"))
        self.assertIn("не рекомендация", fake.text_of("warning"))
        self.assertIn("Нет оснований", fake.text_of("error"))
        self.assertIn("не показала преимущества", fake.text_of("markdown"))
        self.assertIn("Маржа букмекера", {c[1][0] for c in fake.names("metric")})
        self.assertGreaterEqual(len(fake.names("dataframe")), 2)
        low = {c[1][0]: c[1][1] for c in fake.names("metric")}["Маржа букмекера"]
        fake2, _ = run_page("pages/6_Odds_Analysis.py", {"Коэффициент: победа хозяев": 1.5, "Коэффициент: ничья": 3.0,
                                                          "Коэффициент: победа гостей": 3.0}, db_dir=ENVH)
        high = {c[1][0]: c[1][1] for c in fake2.names("metric")}["Маржа букмекера"]
        self.assertNotEqual(low, high)                                        # odds inputs really drive the numbers

    def test_without_history_comparable_section_is_replaced_by_hint(self):
        env = make_env(); trained_registry(env)
        fake, stopped = run_page("pages/6_Odds_Analysis.py", db_dir=env)
        self.assertFalse(stopped)
        self.assertIn("build_history", fake.text_of("info"))


class TestDataManagementPage(unittest.TestCase):
    def test_regular_user_gets_export_only(self):
        fake, stopped = run_page("pages/7_Data_Management.py", db_dir=ENVH)
        self.assertTrue(stopped)
        labels = [c[1][0] for c in fake.names("download_button")]
        self.assertTrue(any("матчи и статистику" in l for l in labels))
        self.assertTrue(any("историю прогнозов" in l.lower() for l in labels))
        self.assertIn("режиме администратора", fake.text_of("info"))
        self.assertEqual(fake.names("tabs"), [])

    def test_admin_sees_tools_and_api_status_never_leaks_values(self):
        with mock.patch.dict(os.environ, {"API_FOOTBALL_KEY": "SUPER-SECRET-123"}):
            fake, stopped = run_page("pages/7_Data_Management.py", ADMIN, db_dir=ENVH)
        self.assertFalse(stopped, fake.text_of("error"))
        self.assertEqual(len(fake.names("tabs")[0][1][0]), 5)
        self.assertNotIn("SUPER-SECRET-123", str(fake.calls))
        self.assertTrue(any(c[1][0] == "Обучить кандидата" for c in fake.names("button")))

    def test_upload_preview_then_commit_requires_confirmation(self):
        env = make_env()
        content = season_csv("2023/24", 7).encode()
        ov = {**ADMIN, "Сезон (например 2026/27)": "2027/28", "CSV-файл": FakeUpload(content)}
        fake, _ = run_page("pages/7_Data_Management.py", ov, db_dir=env)
        m = {c[1][0]: c[1][1] for c in fake.names("metric")}
        self.assertEqual((m["Новых матчей"], m["Изменённых"]), (56, 0))
        db_path = env / "processed" / "eredivisie.db"
        count = lambda: sqlite3.connect(db_path).execute("SELECT COUNT(*) FROM matches WHERE season='2027/28'").fetchone()[0]
        self.assertEqual(count(), 0)                                                  # preview alone writes nothing
        run_page("pages/7_Data_Management.py", {**ov, "Загрузить в базу": True}, db_dir=env)
        self.assertEqual(count(), 0)                                                  # button without confirmation: nothing
        fake, _ = run_page("pages/7_Data_Management.py", {**ov, "Загрузить в базу": True,
                           "Подтверждаю загрузку (изменённые матчи будут обновлены)": True}, db_dir=env)
        self.assertEqual(count(), 56)
        self.assertIn("Загружено матчей: 56", fake.text_of("success"))
        self.assertTrue(any((env / "raw" / "manual_upload").glob("*.csv")))

    def test_bad_upload_shows_clear_error(self):
        env = make_env()
        fake, _ = run_page("pages/7_Data_Management.py", {**ADMIN, "CSV-файл": FakeUpload(b"Foo,Bar\n1,2\n")}, db_dir=env)
        self.assertIn("обязательных колонок", fake.text_of("error"))
        fake, _ = run_page("pages/7_Data_Management.py", {**ADMIN, "Сезон (например 2026/27)": "2027", "CSV-файл": FakeUpload(season_csv("2023/24", 7).encode())}, db_dir=env)
        self.assertIn("формате 2025/26", fake.text_of("error"))

    def test_refresh_reports_per_season_results(self):
        env = make_env()

        class FakeProvider:
            def fetch_season(self, season):
                if season == "2018/19":
                    raise providers.ProviderError("Download failed for 2018/19")
                return raw_file(season, 5)
        with mock.patch.object(providers, "FootballDataCoUkProvider", FakeProvider):
            fake, _ = run_page("pages/7_Data_Management.py", {**ADMIN, "Сезоны": ["2027/28", "2018/19"],
                               "Обновить с football-data.co.uk": True}, db_dir=env)
        self.assertIn("загружено матчей 56", fake.text_of("success"))
        self.assertIn("Download failed", fake.text_of("error"))

    def test_validation_tab_runs(self):
        fake, _ = run_page("pages/7_Data_Management.py", {**ADMIN, "Запустить проверку качества данных": True}, db_dir=make_env())
        self.assertTrue(any(c[0] == "download_button" and "журнал" in c[1][0] for c in fake.calls))
        self.assertGreaterEqual(len(fake.names("dataframe")), 3)


if __name__ == "__main__":
    unittest.main()
