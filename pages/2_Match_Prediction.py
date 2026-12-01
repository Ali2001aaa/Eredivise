from datetime import date, timedelta

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.evaluation import risk
from src.features.pre_match import fixture_features
from src.prediction.pre_match import PredictionUnavailable, predict_fixture
from src.ui import common as ui
from src.ui import views

ui.page_setup("Прогноз матча")
admin = ui.admin_mode()
ctx = ui.load_context()
prod = ui.load_production()
if prod is None:
    st.stop()
bundle, meta = prod
rel, state, wide = ui.reliability(), ctx["state"], ctx["wide"]

season = sorted(wide["season"].unique())[-1]
cur = wide[wide["season"] == season]
teams = sorted(set(cur["home"]) | set(cur["away"]))
earliest = state.last_day + timedelta(days=1)

c1, c2, c3 = st.columns(3)
home = c1.selectbox("Хозяева", teams, index=0, format_func=views.team_label)
away = c2.selectbox("Гости", teams, index=min(1, len(teams) - 1), format_func=views.team_label)
latest = earliest + timedelta(days=365)
when = c3.date_input("Дата матча", value=min(max(date.today(), earliest), latest), min_value=earliest, max_value=latest)
st.caption(f"Прогноз строится по матчам до {state.last_day}. Дата матча должна быть позже последнего сыгранного.")
if admin:
    st.caption(f"Версия модели {meta['version']}, обучена на данных до {meta['train_data']['last_date']}.")

if home == away:
    st.error("Выберите разные команды.")
    st.stop()
try:
    fx = fixture_features(state, home, away, when.isoformat())
except ValueError as exc:
    st.error(str(exc))
    st.stop()

try:
    pred = predict_fixture(bundle, fx, rel)
except PredictionUnavailable as exc:
    st.error(risk.INSUFFICIENT_MSG)
    st.caption(str(exc))
    st.error("Недостаточно уверенности — на этот прогноз полагаться не следует.")
    st.dataframe(views.reliability_table_ru(risk.assess_uncertainty(fx, [1 / 3] * 3, [1 / 3] * 3, wide, meta), rel), hide_index=True)
    st.stop()

assess = risk.assess_uncertainty(fx, list(pred["outcome"]["primary"].values()), list(pred["outcome"]["dixon_coles"].values()),
                                 wide, meta, rel["outcome_1x2"])


def render(pred):
    p = pred["outcome"]["primary"]
    st.subheader("Исход матча (1X2)")
    st.caption(views.badge(pred["outcome"]["reliability"], rel) + ". Преимущество над коэффициентами букмекеров НЕ показано.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Победа хозяев", f"{p['H']:.1%}")
    m2.metric("Ничья", f"{p['D']:.1%}")
    m3.metric("Победа гостей", f"{p['A']:.1%}")
    fig = go.Figure(go.Bar(x=["Хозяева", "Ничья", "Гости"], y=[p["H"], p["D"], p["A"]], text=[f"{v:.1%}" for v in p.values()]))
    fig.update_layout(yaxis_tickformat=".0%", height=280, margin=dict(t=10, b=10))
    st.plotly_chart(fig)
    if admin:
        st.dataframe(views.fmt_pct(views.outcome_table(pred), ["Победа хозяев", "Ничья", "Победа гостей"]), hide_index=True)

    st.subheader("Голы и счёт")
    g = pred["counts"].get("goals", {})
    if g:
        a1, a2 = st.columns(2)
        a1.metric("Ожидаемые голы хозяев (GLM)", f"{g['home']['mu']:.2f}")
        a2.metric("Ожидаемые голы гостей (GLM)", f"{g['away']['mu']:.2f}")
    st.caption("Вероятности счёта считаются отдельной моделью, поэтому ожидаемые голы в ней могут немного отличаться: "
               f"хозяева {pred['dc_expected_goals']['home']:.2f}, гости {pred['dc_expected_goals']['away']:.2f}.")
    heat = px.imshow(pred["score_matrix"], x=list(range(7)), y=list(range(7)), text_auto=".1%", aspect="auto",
                     labels=dict(x="Голы гостей", y="Голы хозяев", color="Вероятность"))
    heat.update_layout(height=420, margin=dict(t=10, b=10))
    st.plotly_chart(heat)
    sl = pred["scorelines"].copy()
    sl["Счёт"] = sl["home_goals"].astype(str) + ":" + sl["away_goals"].astype(str)
    st.dataframe(views.fmt_pct(sl[["Счёт", "probability"]].rename(columns={"probability": "Вероятность"}), ["Вероятность"]),
                 hide_index=True)
    st.markdown("**Тоталы голов и «обе забьют»**")
    st.dataframe(views.fmt_pct(views.goal_markets_table(pred, rel), ["Вероятность"]), hide_index=True)
    st.caption(rel["_legend"])

    st.subheader("Удары, угловые, фолы, карточки")
    ct = views.counts_table(pred, rel)
    st.dataframe(ct if admin else ct.drop(columns=["Модель"]), hide_index=True)
    st.caption("Интервал 80% - диапазон, в который показатель попадает примерно в 8 матчах из 10. " + rel["_legend"])
    with st.expander("Вероятности порогов по тоталу (в основном: навык не показан)"):
        for name, tbl in views.over_tables(pred, rel).items():
            st.markdown(f"**{name}**")
            st.dataframe(views.fmt_pct(tbl, ["Вероятность"]), hide_index=True)


head, reasons = views.user_reliability(assess)
if assess["overall"] == "insufficient":
    st.error(risk.INSUFFICIENT_MSG + "\n\nНедостаточно уверенности — на этот прогноз полагаться не следует.")
elif assess["overall"] == "warn":
    st.warning(head)
else:
    st.success(head)
for r in reasons:
    st.markdown(f"- {r}")

if assess["overall"] == "insufficient":
    with st.expander("Показать расчёт всё равно (не рекомендуется)"):
        render(pred)
else:
    render(pred)

with st.expander("Подробнее о надёжности прогноза"):
    st.dataframe(views.reliability_table_ru(assess, rel), hide_index=True)
    st.caption("Пороги в этой таблице выбраны экспертно, а не подобраны по данным.")
st.caption("Прогноз - оценка вероятностей, а не гарантия исхода. Это не рекомендация делать ставки.")
