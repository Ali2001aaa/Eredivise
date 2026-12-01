import pandas as pd
import streamlit as st

from config import settings
from src.data import database as db
from src.data.config_status import API_KEYS, key_status
from src.data.export import export_matches, export_quality_log
from src.data.providers import FootballDataCoUkProvider
from src.data.upload import UploadError, commit_upload, preview_upload, read_upload, refresh_from_provider
from src.data.validation import missing_by_column, run_validation
from src.ui import common as ui

ui.page_setup("Data Management")
admin = ui.admin_mode()
ctx = ui.load_context()
wide = ctx["wide"]

# ------------------------------------------------------------------ export (for everyone)
st.subheader("Экспорт данных")
seasons = sorted(wide["season"].unique())
season = st.selectbox("Сезон", ["Все сезоны"] + seasons, index=len(seasons))
exp = export_matches(wide, None if season.startswith("Все") else season)
st.caption(f"{len(exp)} матчей. Колонки: счёт, статистика команд, источник данных и время загрузки.")
st.download_button("Скачать матчи и статистику (CSV)", exp.to_csv(index=False).encode("utf-8-sig"),
                   file_name=f"eredivisie_matches_{season.replace('/', '-').replace(' ', '_')}.csv", mime="text/csv")
hist = ui.history()
if hist is not None:
    st.download_button("Скачать историю прогнозов вне выборки: исход 1X2 (CSV)", hist["outcome"].to_csv(index=False).encode("utf-8-sig"),
                       file_name="eredivisie_prediction_history_outcome.csv", mime="text/csv")

if not admin:
    st.info("Загрузка, обновление и проверка данных доступны в режиме администратора (боковая панель).")
    st.stop()

# ------------------------------------------------------------------ administrator tools
st.divider()
st.header("Для администратора")
tabs = st.tabs(["Загрузка CSV", "Обновление базы", "Проверка данных", "API", "Переобучение"])

with tabs[0]:
    st.markdown("Файл в формате football-data.co.uk. Перед записью показывается, что изменится; исходный файл сохраняется отдельной копией.")
    season_in = st.text_input("Сезон (например 2026/27)", value=ctx["wide"]["season"].max())
    up = st.file_uploader("CSV-файл", type=["csv"])
    if up is not None:
        content = up.getvalue()
        try:
            raw = read_upload(content, season_in, getattr(up, "name", "upload.csv"))
        except UploadError as exc:
            st.error(str(exc))
        else:
            conn = db.connect(settings.DB_PATH)
            try:
                prev = preview_upload(conn, raw)
            finally:
                conn.close()
            a, b, c, d = st.columns(4)
            a.metric("Строк в файле", prev["rows_in_file"])
            b.metric("Новых матчей", prev["new"])
            c.metric("Изменённых", prev["changed"])
            d.metric("Без изменений", prev["unchanged"])
            if prev["excluded_or_duplicate"]:
                st.warning(f"{prev['excluded_or_duplicate']} строк будут исключены (нет даты/команды или дубликат); причины попадут в журнал качества.")
            if not prev["stat_columns_present"]:
                st.warning("В файле нет колонок статистики (удары, угловые, фолы, карточки): они останутся пустыми.")
            if len(prev["issues"]):
                st.dataframe(prev["issues"], hide_index=True)
            ok = st.checkbox("Подтверждаю загрузку (изменённые матчи будут обновлены)")
            if st.button("Загрузить в базу") and ok:
                conn = db.connect(settings.DB_PATH)
                try:
                    res = commit_upload(conn, raw, content)
                finally:
                    conn.close()
                st.success(f"Загружено матчей: {res['summary']['matches_loaded']}. Копия файла: {res['saved_to']}")
                ui.clear_caches()

with tabs[1]:
    st.markdown("Загрузка файлов сезонов с football-data.co.uk. Нужен доступ в интернет.")
    pick = st.multiselect("Сезоны", settings.INGEST_SEASONS, default=[settings.CURRENT_SEASON])
    if st.button("Обновить с football-data.co.uk") and pick:
        conn = db.connect(settings.DB_PATH)
        try:
            with st.spinner("Загрузка…"):
                res = refresh_from_provider(conn, FootballDataCoUkProvider(), pick)
                run_validation(conn)
        finally:
            conn.close()
        for r in res:
            (st.success if r["ok"] else st.error)(f"{r['season']}: " + (f"загружено матчей {r['summary']['matches_loaded']}" if r["ok"] else r["error"]))
        ui.clear_caches()

with tabs[2]:
    if st.button("Запустить проверку качества данных"):
        conn = db.connect(settings.DB_PATH)
        try:
            findings = run_validation(conn)
        finally:
            conn.close()
        if findings.empty:
            st.success("Проблем не найдено.")
        else:
            st.dataframe(findings.groupby(["severity", "check"]).size().rename("количество").reset_index(), hide_index=True)
            st.dataframe(findings[findings["severity"] != "info"].head(200), hide_index=True)
    st.markdown("**Пропуски по колонкам**")
    conn = db.connect(settings.DB_PATH)
    try:
        st.dataframe(missing_by_column(conn).reset_index().rename(columns={"index": "колонка"}), hide_index=True)
        st.download_button("Скачать журнал качества данных (CSV)", export_quality_log(conn).to_csv(index=False).encode("utf-8-sig"),
                           file_name="data_quality_log.csv", mime="text/csv")
    finally:
        conn.close()
    cov = ctx["coverage"]
    st.markdown("**Покрытие по сезонам**")
    st.dataframe(cov, hide_index=True)

with tabs[3]:
    try:
        secrets = dict(st.secrets)
    except Exception:
        secrets = {}
    st.dataframe(pd.DataFrame(key_status(secrets=secrets)).rename(columns={"name": "Параметр", "provider": "Источник", "configured": "Задан", "where": "Где"}),
                 hide_index=True)
    st.markdown("Ключи не хранятся в коде и не показываются здесь. Задайте их переменной окружения (см. `.env.example`) "
                "или в `.streamlit/secrets.toml`:")
    st.code("\n".join(f'{k} = "..."' for k in API_KEYS), language="toml")
    st.caption("Ключ API-Football нужен только для live-данных (страница Live Predictions, ещё не готова).")

with tabs[4]:
    ui.retrain_panel(ctx["feats"])
