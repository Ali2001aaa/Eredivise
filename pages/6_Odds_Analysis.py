import streamlit as st

from src.evaluation import odds_analysis as OA
from src.evaluation import risk
from src.features.pre_match import fixture_features
from src.prediction.pre_match import PredictionUnavailable, predict_fixture
from src.ui import common as ui
from src.ui import views

ui.page_setup("Odds Analysis")
admin = ui.admin_mode()
st.warning("Исследовательский инструмент для сравнения модели с рынком, а не рекомендация делать ставки. "
           "Положительный EV не доказывает преимущество, а прошлые результаты не гарантируют будущих.")
ctx = ui.load_context()
prod = ui.load_production()
if prod is None:
    st.stop()
bundle, meta = prod
rel, state, wide = ui.reliability(), ctx["state"], ctx["wide"]

home, away, when = ui.fixture_inputs(ctx)
st.subheader("Коэффициенты (десятичные)")
o1, o2, o3 = st.columns(3)
odds = {"H": o1.number_input("Коэффициент: победа хозяев", min_value=1.01, value=2.00, step=0.05),
        "D": o2.number_input("Коэффициент: ничья", min_value=1.01, value=3.40, step=0.05),
        "A": o3.number_input("Коэффициент: победа гостей", min_value=1.01, value=3.80, step=0.05)}

try:
    fx = fixture_features(state, home, away, when.isoformat())
except ValueError as exc:
    st.error(str(exc))
    st.stop()
try:
    pred = predict_fixture(bundle, fx, rel)
except PredictionUnavailable:
    st.error(risk.INSUFFICIENT_MSG + "\n\nНедостаточно уверенности — на этот прогноз полагаться не следует.")
    st.stop()
assess = risk.assess_uncertainty(fx, list(pred["outcome"]["primary"].values()), list(pred["outcome"]["dixon_coles"].values()),
                                 wide, meta, rel["outcome_1x2"])
head, reasons = views.user_reliability(assess)
(st.error if assess["overall"] == "insufficient" else st.warning if assess["overall"] == "warn" else st.success)(head)
for r in reasons:
    st.markdown(f"- {r}")

p_model = pred["outcome"]["primary"]
imp = OA.implied(odds)
tbl = OA.edge_ev_table(p_model, odds)
st.metric("Маржа букмекера", f"{imp['overround']:.1%}")
show = tbl.assign(**{"Коэффициент": tbl["odds"].round(2), "Вероятность по коэффициенту (с маржой)": tbl["p_raw"],
                     "Вероятность рынка (без маржи)": tbl["p_market"], "Вероятность модели": tbl["p_model"],
                     "Расхождение, п.п.": tbl["edge_pp"].round(1), "EV на 1 ед. ставки": tbl["ev"].map(lambda v: f"{v:+.1%}")})
st.dataframe(views.fmt_pct(show[["Исход", "Коэффициент", "Вероятность по коэффициенту (с маржой)", "Вероятность рынка (без маржи)",
                                  "Вероятность модели", "Расхождение, п.п.", "EV на 1 ед. ставки"]],
                           ["Вероятность по коэффициенту (с маржой)", "Вероятность рынка (без маржи)", "Вероятность модели"]), hide_index=True)
st.caption("EV = вероятность модели × коэффициент − 1. «Без маржи» - вероятности рынка, пересчитанные так, чтобы сумма равнялась 100%.")

st.subheader("Как вели себя сопоставимые матчи в истории")
hist = ui.history()
if hist is None:
    st.info("История прогнозов ещё не подготовлена (администратор: `python -m scripts.build_history`), поэтому сопоставимые матчи недоступны.")
else:
    odds_h = ui.odds_history(sorted({s for s in wide["season"].unique() if s >= "2023/24"}))
    rows, locals_ = [], {}
    for k in OA.OUTCOMES:
        c = OA.comparable_history(hist["outcome"], ctx["feats"], odds_h, k, p_model[k])
        locals_[k] = c
        rows.append({"Исход": OA.OUTCOME_RU[k], "Вероятность модели": f"{p_model[k]:.0%}", "Сопоставимых матчей": c["n"],
                     "Фактическая частота": "—" if not c["n"] else f"{c['observed']:.0%} ({c['ci'][0]:.0%}–{c['ci'][1]:.0%})",
                     "Доход по рыночным коэффициентам": "—" if c["n_odds"] < 2 else f"{c['roi']:+.1%} (n={c['n_odds']})"})
    import pandas as pd
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(f"Сопоставимые: матчи, где модель давала этому исходу вероятность в пределах ±{OA.COMPARABLE_WIDTH:.0%} от текущей. "
               "Диапазон в скобках - 95% доверительный интервал. Доход считается по средним закрывающим коэффициентам рынка и без учёта ограничений на ставки.")
    best = tbl.sort_values("ev", ascending=False).iloc[0]["outcome"]
    basis = OA.assess_basis(locals_[best], p_model[best], assess["overall"], rel["vs_bookmakers"])
    st.subheader(f"Оценка оснований (по исходу с наибольшим EV: {OA.OUTCOME_RU[best].lower()})")
    for r in basis["reasons"]:
        st.markdown(f"- {r}")
    st.error(basis["verdict"]) if basis["reasons"] else st.info(basis["verdict"])

mv = ui.read_report("final_test_vs_market_all_matches.csv")
if mv is not None and "logreg" in set(mv["model"]):
    r = mv[mv["model"] == "logreg"].iloc[0]
    st.caption(f"Для справки: на отложенном сезоне качество вероятностей модели (log loss) {r['model_log_loss']:.3f} против "
               f"{r['market_log_loss']:.3f} у средних закрывающих коэффициентов на {int(r['n'])} матчах (меньше = лучше).")
