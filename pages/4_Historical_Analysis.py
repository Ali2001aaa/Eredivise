import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui import common as ui
from src.ui import history_views as hv
from src.ui import views

ui.page_setup("Historical Analysis")
admin = ui.admin_mode()
ctx = ui.load_context()
feats, rel = ctx["feats"], ui.reliability()
hist = ui.history()
if hist is None:
    st.info("История прогнозов ещё не подготовлена. Администратор может создать её командой `python -m scripts.build_history`.")
    st.stop()

st.caption("Только прогнозы вне выборки: каждый матч предсказан моделью, обученной на матчах до него (не «подогнано задним числом»).")

seasons = hv.seasons_available(hist, feats)
c1, c2, c3 = st.columns(3)
season = c1.selectbox("Сезон", ["Все сезоны"] + seasons, index=len(seasons))
teams = hv.teams_available(hist, feats, None if season.startswith("Все") else season)
team = c2.selectbox("Команда", ["Все команды"] + teams, format_func=lambda t: t if t.startswith("Все") else views.team_label(t))
TYPES = {"Исход матча (1X2)": None, "Голы": "goals", "Удары": "shots", "Удары в створ": "shots_on_target", "Угловые": "corners",
         "Фолы": "fouls", "Жёлтые карточки": "yellow_cards", "Красные карточки": "red_cards", "Тоталы голов и «обе забьют»": "markets"}
ptype = c3.selectbox("Тип прогноза", list(TYPES))
season_f = None if season.startswith("Все") else season
team_f = None if team.startswith("Все") else team
kind = TYPES[ptype]
ACT = {"H": "Победа хозяев", "D": "Ничья", "A": "Победа гостей"}


def small_note(n):
    if n < 30:
        st.warning(f"Выбрано только {n} матчей: выводы по такой выборке ненадёжны.")


if kind is None:
    t = hv.outcome_table(hist, feats, season_f, team_f)
    if t.empty:
        st.info("Нет матчей по выбранным фильтрам.")
        st.stop()
    s = hv.outcome_summary(t)
    small_note(s["n"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Матчей", s["n"])
    m2.metric("Точность исхода", f"{s['accuracy']:.0%}")
    m3.metric("Средняя вероятность реального исхода", f"{s['avg_p_actual']:.0%}")
    if "base_log_loss" in s:
        m4.metric("Качество вероятностей (log loss)", f"{s['log_loss']:.3f}", f"{s['log_loss'] - s['base_log_loss']:+.3f} к простым частотам", delta_color="inverse")
    st.caption(views.badge(rel["outcome_1x2"], rel) + ". Меньше log loss = лучше. Ничьи модель почти не предсказывает.")

    st.subheader("Предсказанный и фактический исход по матчам")
    show = t.assign(Дата=t["date_utc"].str[:10], Хозяева=t["home"].map(views.team_label), Гости=t["away"].map(views.team_label),
                    Факт=t["actual"].map(ACT), **{"Победа хозяев": t["p_H"], "Ничья": t["p_D"], "Победа гостей": t["p_A"],
                                                  "Вероятность факта": t["p_actual"]}, Угадан=t["correct"].map({True: "✅", False: "❌"}))
    st.dataframe(views.fmt_pct(show[["Дата", "Хозяева", "Гости", "score", "Факт", "Победа хозяев", "Ничья", "Победа гостей",
                                      "Вероятность факта", "Угадан"]].rename(columns={"score": "Счёт"}),
                               ["Победа хозяев", "Ничья", "Победа гостей", "Вероятность факта"]), hide_index=True)

    labels = [f"{r.date_utc[:10]}  {views.team_label(r.home)} – {views.team_label(r.away)}  {r.score}" for r in t.itertuples()]
    pick = st.selectbox("Разобрать матч", labels, index=len(labels) - 1)
    r = t.iloc[labels.index(pick)]
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Победа хозяев", f"{r.p_H:.0%}")
    a2.metric("Ничья", f"{r.p_D:.0%}")
    a3.metric("Победа гостей", f"{r.p_A:.0%}")
    a4.metric("Фактический исход", ACT[r.actual])

    st.subheader("Насколько вероятности соответствуют реальности")
    which = st.selectbox("Исход", ["H", "D", "A"], format_func=lambda k: ACT[k])
    cal = hv.calibration_points(t, which)
    if cal.empty:
        st.info("Для диаграммы нужно хотя бы 10 матчей.")
    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="идеально"))
        fig.add_trace(go.Scatter(x=cal["mean_predicted"], y=cal["observed"], mode="lines+markers", name="модель"))
        fig.update_layout(xaxis_title="Предсказанная вероятность", yaxis_title="Как часто это случалось", height=380)
        st.plotly_chart(fig)
        st.dataframe(views.fmt_pct(cal.rename(columns={"n": "Матчей", "mean_predicted": "Предсказано", "observed": "Фактически", "gap": "Разница"}),
                                   ["Предсказано", "Фактически", "Разница"]), hide_index=True)
        st.caption("Если линия близка к диагонали, вероятности честные: события с прогнозом 60% происходят примерно в 60% случаев.")
    roll = hv.rolling_outcome(t)
    if not roll.empty:
        st.subheader("Качество во времени (скользящее среднее log loss, меньше = лучше)")
        st.plotly_chart(px.line(roll, x="date", y=["Модель", "Простые частоты лиги"]))

elif kind == "markets":
    mk = st.selectbox("Рынок", list(hv.MARKETS), format_func=lambda k: hv.MARKETS[k])
    t = hv.markets_table(hist, feats, mk, season_f, team_f)
    if t.empty:
        st.info("Нет матчей по выбранным фильтрам.")
        st.stop()
    s = hv.markets_summary(t)
    small_note(s["n"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Матчей", s["n"])
    m2.metric("Как часто событие происходило", f"{s['observed']:.0%}")
    m3.metric("Средний прогноз модели", f"{s['mean_predicted']:.0%}")
    if "base_log_loss" in s:
        m4.metric("Log loss (простая доля)", f"{s['log_loss']:.3f}", f"{s['log_loss'] - s['base_log_loss']:+.3f}", delta_color="inverse")
    st.caption(views.badge(rel["goal_markets"][mk], rel) + ". Эти рынки на финальном тесте не оказались лучше простой доли матчей.")
    show = t.assign(Дата=t["date_utc"].str[:10], Хозяева=t["home"].map(views.team_label), Гости=t["away"].map(views.team_label),
                    Факт=t["actual"].map({1.0: "да", 0.0: "нет"}))
    st.dataframe(views.fmt_pct(show[["Дата", "Хозяева", "Гости", "score", "p", "Факт"]].rename(columns={"score": "Счёт", "p": "Прогноз"}), ["Прогноз"]),
                 hide_index=True)
    cal = hv.M.calibration_table(t["actual"].to_numpy(), t["p"].to_numpy(), 5) if len(t) >= 10 else None
    if cal is not None:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="идеально"))
        fig.add_trace(go.Scatter(x=cal["mean_predicted"], y=cal["observed"], mode="lines+markers", name="модель"))
        fig.update_layout(xaxis_title="Предсказанная вероятность", yaxis_title="Как часто это случалось", height=380)
        st.plotly_chart(fig)

else:
    side = st.radio("Сторона", ["home", "away", "total"], horizontal=True, format_func=lambda k: views.SIDE_RU[k])
    t = hv.counts_table(hist, feats, kind, side, season_f, team_f)
    if t.empty:
        st.info("Нет матчей по выбранным фильтрам.")
        st.stop()
    s = hv.counts_summary(t)
    small_note(s["n"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Матчей", s["n"])
    m2.metric("Средняя ошибка (MAE)", f"{s['mae']:.2f}")
    m3.metric("Смещение (прогноз − факт)", f"{s['bias']:+.2f}")
    m4.metric("Попадание в интервал 80%", f"{s['coverage']:.0%}")
    st.caption(views.badge(rel[kind][side], rel) + f". Фактическое среднее: {s['mean_actual']:.2f} за матч.")
    show = t.assign(Дата=t["date_utc"].str[:10], Хозяева=t["home"].map(views.team_label), Гости=t["away"].map(views.team_label),
                    Факт=t["actual"].astype(int), Прогноз=t["predicted"].round(2), Ошибка=t["error"].round(2),
                    Интервал=t["lo"].astype(int).astype(str) + "–" + t["hi"].astype(int).astype(str),
                    В_интервале=t["inside"].map({True: "✅", False: "❌"}))
    st.dataframe(show[["Дата", "Хозяева", "Гости", "Факт", "Прогноз", "Ошибка", "Интервал", "В_интервале"]], hide_index=True)
    st.subheader("Прогноз и факт")
    st.plotly_chart(px.scatter(t, x="predicted", y="actual", labels={"predicted": "Прогноз", "actual": "Факт"}))
    cA, cB = st.columns(2)
    with cA:
        st.markdown("**Распределение ошибок (факт − прогноз)**")
        st.plotly_chart(px.histogram(t, x="error"))
    with cB:
        st.markdown("**Как часто встречались значения (история)**")
        st.plotly_chart(px.bar(hv.actual_distribution(t), x="value", y="count"))
    me = hv.monthly_error(t)
    if len(me) > 1:
        st.markdown("**Качество по месяцам (средняя ошибка)**")
        st.plotly_chart(px.bar(me, x="month", y="mae"))

if admin:
    st.divider()
    st.caption("Для администратора: источники прогнозов в истории.")
    o = hist["outcome"]
    per = o[o["model"] == "logreg"].merge(feats[["match_id", "season"]], on="match_id").groupby("period").agg(
        матчей=("match_id", "size"), сезоны=("season", lambda s: ", ".join(sorted(set(s))))).reset_index()
    per["описание"] = per["period"].map(hv.PERIOD_RU)
    st.dataframe(per, hide_index=True)
