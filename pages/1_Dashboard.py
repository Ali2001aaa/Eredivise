import pandas as pd
import streamlit as st

from src.ui import common as ui
from src.ui import views

ui.page_setup("Dashboard")
admin = ui.admin_mode()
ctx = ui.load_context()
wide, rel = ctx["wide"], ui.reliability()
season = sorted(wide["season"].unique())[-1]
cur = wide[wide["season"] == season]
fin = cur[cur["match_status"] == "FINISHED"].sort_values("date_utc")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Текущий сезон", season)
c2.metric("Сыграно матчей", len(fin))
c3.metric("Последний матч", fin["date_utc"].max()[:10] if len(fin) else "—")
c4.metric("Данные обновлены", str(wide["last_updated"].max())[:10])

prod = ui.load_production(required=False)
if prod is None:
    st.warning("Модель ещё не обучена: прогнозы недоступны.")
else:
    _, meta = prod
    td = meta["train_data"]
    since = int(((wide["match_status"] == "FINISHED") & (wide["date_utc"].str[:10] > td["last_date"])).sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("Модель обновлена", meta["trained_at_utc"][:10])
    m2.metric("Учтены матчи до", td["last_date"])
    m3.metric("Матчей после обновления", since)
    if since > 30:
        st.info("С момента обновления модели сыграно больше 30 матчей: прогнозы станут точнее после обновления.")

left, right = st.columns(2)
with left:
    st.subheader("Последние сыгранные матчи")
    last = fin.tail(10).iloc[::-1]
    if last.empty:
        st.info("В текущем сезоне пока нет сыгранных матчей.")
    else:
        st.dataframe(pd.DataFrame({"Дата": last["date_utc"].str[:10], "Хозяева": last["home"].map(views.team_label),
                                   "Счёт": last["home_goals"].astype(int).astype(str) + ":" + last["away_goals"].astype(int).astype(str),
                                   "Гости": last["away"].map(views.team_label)}), hide_index=True)
with right:
    st.subheader("Ближайшие матчи")
    up = cur[cur["match_status"] == "SCHEDULED"].sort_values("date_utc").head(10)
    if up.empty:
        st.info("Расписание ближайших матчей в данные не загружается. Выберите пару команд на странице «Match Prediction».")
    else:
        st.dataframe(pd.DataFrame({"Дата": up["date_utc"].str[:10], "Хозяева": up["home"].map(views.team_label),
                                   "Гости": up["away"].map(views.team_label)}), hide_index=True)

st.subheader("На что можно полагаться")
ts = views.trust_summary(rel)
for label, title in (("supported", "✅ Проверено на отложенном сезоне"), ("suggestive", "⚠️ Слабый сигнал, не подтверждён"),
                     ("weak", "➖ Эффект есть, но мал"), ("none", "⛔ Не лучше простой средней по лиге")):
    if ts[label]:
        st.markdown(f"**{title}:** " + "; ".join(ts[label]) + ".")
st.caption("Преимущество над коэффициентами букмекеров не показано. Прогноз - оценка вероятностей, а не гарантия исхода.")

if admin:
    st.divider()
    st.subheader("Для администратора: полнота данных (доля матчей, где значение есть у обеих команд)")
    cov = ctx["coverage"]
    cols = [c for c in ["season", "matches", "finished", "teams", "shots_%", "shots_on_target_%", "corners_%", "fouls_%",
                        "yellow_cards_%", "red_cards_%", "expected_goals_%", "possession_%", "referee_%"] if c in cov.columns]
    st.dataframe(cov[cols].tail(6), hide_index=True)
    if prod is not None:
        st.caption(f"Версия модели: {meta['version']}; обучена {meta['trained_at_utc']}.")
    st.dataframe(views.reliability_overview(rel), hide_index=True)
