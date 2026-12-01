"""Shared Streamlit helpers: cached data/model loaders and consistent guard messages."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from config import settings
from src.data import database as db
from src.data.validation import coverage_report, load_wide
from src.features.pre_match import build_state
from src.models.registry import ModelNotFound, ModelRegistry
from src.prediction.pre_match import load_reliability


def page_setup(title: str) -> None:
    st.set_page_config(page_title=f"{title} · Eredivisie", page_icon="⚽", layout="wide")
    st.title(title)


def reports_dir() -> Path:
    return Path(settings.DB_PATH).parent / "reports"


def registry() -> ModelRegistry:
    return ModelRegistry(settings.ARTIFACTS_DIR)


def selection() -> dict:
    return json.loads((settings.ROOT / "config" / "final_selection.json").read_text(encoding="utf-8"))


def reliability() -> dict:
    return load_reliability()


def read_report(name: str) -> pd.DataFrame | None:
    f = reports_dir() / name
    return pd.read_csv(f) if f.exists() else None


def report_or_hint(name: str, script: str) -> pd.DataFrame | None:
    df = read_report(name)
    if df is None:
        st.info(f"Файл `{name}` не найден. Он создаётся командой `python -m {script}`.")
    return df


@st.cache_resource(show_spinner="Загружаю данные и считаю признаки…")
def _load_context(db_path: str, mtime: float):
    conn = db.connect(db_path)
    try:
        wide = load_wide(conn)
        feats, state = build_state(wide)
        cov = coverage_report(conn)
    finally:
        conn.close()
    return {"wide": wide, "feats": feats, "state": state, "coverage": cov}


def load_context() -> dict:
    """Returns the data context or stops the page with an actionable message."""
    p = Path(settings.DB_PATH)
    if not p.exists():
        st.error(f"База данных не найдена: `{p}`. Запустите `python -m scripts.run_phase1` "
                 "или укажите путь к существующей базе.")
        st.stop()
    ctx = _load_context(str(p), p.stat().st_mtime)
    if ctx["wide"].empty or ctx["state"] is None:
        st.error("В базе нет матчей. Запустите `python -m scripts.run_phase1`.")
        st.stop()
    return ctx


@st.cache_resource(show_spinner="Загружаю модель…")
def _load_production(artifacts_dir: str, version: str):
    return ModelRegistry(artifacts_dir).load(version)


def load_production(required: bool = True):
    """(bundle, meta) of the CURRENT version, or None (and a guide message if required)."""
    reg = registry()
    v = reg.current_version()
    if not v:
        if required:
            st.warning("Боевая модель ещё не обучена. Откройте страницу «Model Performance», вкладка «Переобучение», "
                       "или запустите `python -m scripts.train_production`.")
        return None
    try:
        return _load_production(str(settings.ARTIFACTS_DIR), v)
    except ModelNotFound as exc:
        st.error(str(exc))
        return None


def clear_caches() -> None:
    st.cache_resource.clear()


def admin_mode() -> bool:
    """Technical sections (versions, retraining, validation reports) are hidden unless this is switched on
    (sidebar checkbox, or environment variable EREDIVISIE_ADMIN=1)."""
    if os.environ.get("EREDIVISIE_ADMIN") == "1":
        return True
    return bool(st.sidebar.checkbox("Режим администратора", value=False, key="admin_mode"))


# ------------------------------------------------------------------ history / odds / fixture picker / retrain panel
@st.cache_resource(show_spinner="Загружаю историю прогнозов…")
def _history(reports: str, mtime: float):
    from src.evaluation.history import load_history
    return load_history(reports)


def history() -> dict | None:
    f = reports_dir() / "history_outcome.csv"
    return _history(str(reports_dir()), f.stat().st_mtime) if f.exists() else None


@st.cache_resource(show_spinner=False)
def _odds_history(raw_dir: str, seasons: tuple):
    from src.data.odds import load_odds
    return load_odds(Path(raw_dir), list(seasons), source="market_avg_closing")


def odds_history(seasons) -> pd.DataFrame:
    """Market-average closing odds per match for the given seasons (empty frame if raw files are unavailable)."""
    odds, _ = _odds_history(str(settings.DATA_RAW), tuple(seasons))
    return odds


def fixture_inputs(ctx: dict):
    """Home / away / date pickers for a future match. Returns (home, away, date) and stops the page on invalid input."""
    from datetime import date, timedelta
    from src.ui import views
    wide, state = ctx["wide"], ctx["state"]
    season = sorted(wide["season"].unique())[-1]
    cur = wide[wide["season"] == season]
    teams = sorted(set(cur["home"]) | set(cur["away"]))
    earliest = state.last_day + timedelta(days=1)
    latest = earliest + timedelta(days=365)
    c1, c2, c3 = st.columns(3)
    home = c1.selectbox("Хозяева", teams, index=0, format_func=views.team_label)
    away = c2.selectbox("Гости", teams, index=min(1, len(teams) - 1), format_func=views.team_label)
    when = c3.date_input("Дата матча", value=min(max(date.today(), earliest), latest), min_value=earliest, max_value=latest)
    if home == away:
        st.error("Выберите разные команды.")
        st.stop()
    return home, away, when


def retrain_panel(feats: pd.DataFrame) -> None:
    from src.models.production import FinalTestNotRun, retrain
    st.markdown("Кандидат обучается по замороженному выбору моделей на **всех** подходящих матчах и сохраняется как новая версия. "
                "Текущую модель он заменяет только если проходит проверки: (1) на последних матчах основная модель всё ещё "
                "лучше базы «частот лиги»; (2) на новых матчах, которых действующая модель не видела, он не значимо хуже неё "
                "(нужно не менее 30 новых матчей).")
    force = st.checkbox("Принудительно (обходит проверку по новым матчам; проверку против базы обойти нельзя)")
    if st.button("Обучить кандидата"):
        reg = registry()
        with st.spinner("Обучение и проверка…"):
            try:
                d = retrain(feats, selection(), reg, force=force)
            except FinalTestNotRun as exc:
                st.error(f"{exc}")
                d = None
        if d:
            (st.success if d["promoted"] else st.warning)(f"{d['status']}: {d['reason']}")
            st.caption(f"Сохранена версия {d['version']}.")
            st.json(reg.load(d["version"])[1].get("gate", {}))
            clear_caches()
