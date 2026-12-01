import pandas as pd
import streamlit as st

from src.ui import common as ui
from src.ui import views

ui.page_setup("Точность модели")
admin = ui.admin_mode()
ctx = ui.load_context()
feats, reg, rel = ctx["feats"], ui.registry(), ui.reliability()

st.subheader("Как проверялась модель")
st.markdown("Модель обучалась на сезонах до 2024/25 и проверялась на **отложенном сезоне 2025/26**: эти матчи не использовались ни при "
            "обучении, ни при выборе модели, а каждый прогноз делался только по данным до матча. Проверка проводилась один раз.")
summ = views.outcome_validation_summary(ui.read_report("final_test_outcome.csv"))
if summ is None:
    st.info("Результаты проверки недоступны: отчёт ещё не создан.")
else:
    m1, m2, m3 = st.columns(3)
    m1.metric("Точность исхода (победа/ничья/поражение)", f"{summ['accuracy']:.0%}")
    m2.metric("Простая догадка «всегда победа хозяев»", f"{summ['base_accuracy']:.0%}")
    m3.metric("Матчей в проверке", summ["n"])
    st.caption(f"Главный показатель - качество вероятностей (log loss, меньше = лучше): модель {summ['log_loss']:.3f} против "
               f"{summ['base_log_loss']:.3f} у простых частот лиги. Ничьи модель почти не предсказывает, поэтому одной точности мало.")

ct = views.counts_validation_table(ui.read_report("final_test_counts.csv"), rel)
if ct is not None:
    st.subheader("Удары, угловые, голы и другие показатели")
    st.caption("Ошибка - средняя абсолютная ошибка на матч; «простая средняя» - среднее значение по лиге без учёта команд.")
    st.dataframe(ct, hide_index=True)
    st.caption(rel["_legend"])

st.subheader("На что можно полагаться")
ts = views.trust_summary(rel)
for label, title in (("supported", "✅ Проверено"), ("suggestive", "⚠️ Слабый сигнал, не подтверждён"),
                     ("weak", "➖ Эффект есть, но мал"), ("none", "⛔ Не лучше простой средней по лиге")):
    if ts[label]:
        st.markdown(f"**{title}:** " + "; ".join(ts[label]) + ".")
st.info("Преимущество над коэффициентами букмекеров не показано: на проверочном сезоне модель была на уровне рынка или немного хуже. "
        "Прогнозы - оценка вероятностей, а не рекомендация делать ставки.")

if admin:
    st.divider()
    st.header("Для администратора")
    tabs = st.tabs(["Боевая модель", "Переобучение", "Финальный тест 2025/26", "Walk-forward 2023–25", "По сезонам и командам"])

    # ------------------------------------------------------------------ production model
    with tabs[0]:
        cur = reg.current_version()
        vt = views.versions_table(reg)
        if vt.empty:
            st.info("Версий моделей пока нет. Откройте вкладку «Переобучение».")
        else:
            st.dataframe(vt, hide_index=True)
            meta = reg.current_metadata()
            if meta:
                with st.expander(f"Метаданные текущей версии {cur}"):
                    st.json(meta)
            others = [v for v in vt["Версия"] if v != cur]
            if others:
                st.markdown("**Ручное переключение версии** (старые версии не удаляются и не перезаписываются)")
                choice = st.selectbox("Версия", others)
                ok = st.checkbox("Понимаю, что текущая модель будет заменена этой версией")
                if st.button("Сделать текущей") and ok:
                    reg.promote(choice, "manual promotion (UI)")
                    ui.clear_caches()
                    st.success(f"Текущая версия: {choice}")
        st.markdown("**Что проверено финальным тестом**")
        st.dataframe(views.reliability_overview(rel), hide_index=True)

    # ------------------------------------------------------------------ retrain
    with tabs[1]:
        ui.retrain_panel(feats)

    # ------------------------------------------------------------------ final test
    with tabs[2]:
        st.caption("Однократный тест на отложенном сезоне; прогнозы заморожены до просмотра метрик.")
        for name, title in (("final_test_verdicts.csv", "Заранее заявленные гипотезы"), ("final_test_outcome.csv", "Исход 1X2 (сырые вероятности)"),
                            ("final_test_outcome_bootstrap.csv", "Парный bootstrap: разница log loss (отрицательная = строка лучше)"),
                            ("final_test_vs_market.csv", "Сравнение с закрывающими коэффициентами Pinnacle (как заявлено заранее; только матчи, где они есть)"),
                            ("final_test_vs_market_all_matches.csv", "POST HOC: сравнение со средними закрывающими коэффициентами рынка (все матчи; мягче, чем Pinnacle)"),
                            ("final_test_counts.csv", "Счётчики: выбранная модель против константы"),
                            ("final_test_counts_bootstrap.csv", "Счётчики: парный bootstrap"),
                            ("final_test_goal_markets.csv", "Тоталы и BTTS: Dixon–Coles против базовой доли"),
                            ("final_test_calibration_primary_home.csv", "Калибровка P(победа хозяев)")):
            st.markdown(f"**{title}**")
            df = ui.report_or_hint(name, "scripts.run_final_test --confirm-final-test")
            if df is not None:
                st.dataframe(df.round(4), hide_index=True)
        img = ui.reports_dir() / "final_test_reliability_raw.png"
        if img.exists():
            st.image(str(img), caption="Диаграмма надёжности (сырые вероятности)")

    # ------------------------------------------------------------------ walk-forward
    with tabs[3]:
        st.caption("Расширяющееся окно, переобучение каждые 28 дней, обучение строго до блока.")
        s = ui.report_or_hint("p3_outcome_summary.csv", "scripts.run_phase3")
        if s is not None:
            st.markdown("**Сравнение моделей (все сезоны, сортировка по log loss)**")
            st.dataframe(s[s["season"] == "ALL"].sort_values("log_loss").drop(columns="season").round(4), hide_index=True)
            st.markdown("**По сезонам (log loss)**")
            st.dataframe(s.pivot(index="model", columns="season", values="log_loss").round(4))
        for name, title in (("p3_outcome_bootstrap.csv", "Парный bootstrap"), ("p3_calibration.csv", "Калибровка (fit на раннем сезоне, тест на позднем)"),
                            ("p3_goal_markets.csv", "Тоталы и BTTS"), ("p3_vs_market.csv", "Против рынка")):
            st.markdown(f"**{title}**")
            df = ui.report_or_hint(name, "scripts.run_phase3")
            if df is not None:
                st.dataframe(df.round(4), hide_index=True)
        c = ui.read_report("p3_counts.csv")
        if c is not None:
            st.markdown("**Счётчики**")
            t = st.selectbox("Показатель", sorted(c["target"].unique()), format_func=lambda x: views.TARGET_RU.get(x, x))
            st.dataframe(c[c["target"] == t].round(4), hide_index=True)
        st.markdown("**Важность признаков (permutation, рост log loss при перемешивании)**")
        for name in ("p3_importance_logreg.csv", "p3_importance_hgb.csv"):
            imp = ui.read_report(name)
            if imp is not None:
                st.markdown(f"`{name}`")
                st.dataframe(imp.head(15).round(4), hide_index=True)
        img = ui.reports_dir() / "p3_reliability.png"
        if img.exists():
            st.image(str(img), caption="Диаграмма надёжности: сырые и калиброванные")

    # ------------------------------------------------------------------ by season / team
    with tabs[4]:
        parts = [d for d in (ui.read_report("p3_oof_outcome.csv"), ui.read_report("final_test_oof_outcome.csv")) if d is not None]
        if not parts:
            st.info("Нужны файлы прогнозов вне выборки: `p3_oof_outcome.csv` (scripts.run_phase3) и/или `final_test_oof_outcome.csv`.")
        else:
            oof = pd.concat(parts, ignore_index=True)
            model = st.selectbox("Модель", sorted(oof["model"].unique()), index=sorted(oof["model"].unique()).index("logreg") if "logreg" in set(oof["model"]) else 0)
            group = st.radio("Группировка", ["season", "team"], horizontal=True, format_func=lambda g: "по сезонам" if g == "season" else "по командам")
            tbl = views.performance_by_group(oof, feats, model, group)
            if tbl.empty:
                st.info("Нет данных для этой модели.")
            else:
                if group == "team":
                    tbl["team"] = tbl["team"].map(views.team_label)
                st.dataframe(tbl.round(4), hide_index=True)
                st.caption("n - число матчей; small_sample = меньше 20 матчей, оценке доверять нельзя. Только прогнозы вне выборки.")
