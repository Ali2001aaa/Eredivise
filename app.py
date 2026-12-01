"""Eredivisie Prediction System: entry page. Run:  streamlit run app.py"""
import streamlit as st

from src.ui import common as ui

ui.page_setup("Eredivisie: статистические прогнозы матчей")
st.markdown("""
Приложение оценивает **вероятности и распределения** для матчей Эредивизи по историческим данным и показывает,
насколько этим оценкам можно доверять.

**Что проверено на отложенном сезоне 2025/26** (однократный финальный тест):
исход 1X2 лучше простых частот; удары, удары в створ, угловые и голы *каждой команды* лучше константы.
**Не показано:** преимущество над коэффициентами букмекеров, предсказуемость тоталов, Over/Under, BTTS, карточек.

Страницы слева: **Dashboard**, **Match Prediction**, **Historical Analysis**, **Odds Analysis**, **Data Management**, **Model Performance**.
""")
st.warning("Это исследовательский инструмент, а не рекомендация делать ставки. Прошлые результаты не гарантируют будущих.")
admin = ui.admin_mode()
p = ui.settings.DB_PATH
cur = ui.registry().current_version()
if not p.exists():
    st.error("База данных не найдена. Обратитесь к администратору или запустите `python -m scripts.run_phase1`.")
elif not cur:
    st.warning("Модель ещё не обучена: прогнозы недоступны.")
if admin:
    st.caption(f"База данных: `{p}` ({'найдена' if p.exists() else 'НЕ найдена'}). Боевая модель: `{cur or 'не обучена'}`.")
