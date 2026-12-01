"""Pure view-model helpers: turn predictions / reports into DataFrames. No Streamlit imports (unit-testable)."""
from __future__ import annotations

import pandas as pd

from src.evaluation import metrics as M

ICON = {"supported": "✅", "suggestive": "⚠️", "weak": "➖", "none": "⛔"}
STATUS_ICON = {"ok": "🟢", "warn": "🟡", "bad": "🔴"}
TARGET_RU = {"goals": "Голы", "shots": "Удары", "shots_on_target": "Удары в створ", "corners": "Угловые",
             "fouls": "Фолы", "yellow_cards": "Жёлтые карточки", "red_cards": "Красные карточки"}
SIDE_RU = {"home": "хозяева", "away": "гости", "total": "всего"}
PROBS = ["p_H", "p_D", "p_A"]


def badge(label: str, reliability: dict) -> str:
    return f"{ICON.get(label, '?')} {reliability['_labels'].get(label, label)}"


def outcome_table(pred: dict) -> pd.DataFrame:
    rows = []
    for name, key in (("Логистическая регрессия (основная)", "primary"), ("Dixon–Coles (для сравнения)", "dixon_coles")):
        p = pred["outcome"][key]
        rows.append({"Модель": name, "Победа хозяев": p["H"], "Ничья": p["D"], "Победа гостей": p["A"]})
    return pd.DataFrame(rows)


def goal_markets_table(pred: dict, rel: dict) -> pd.DataFrame:
    names = {"over_1.5": "Тотал больше 1.5", "over_2.5": "Тотал больше 2.5", "over_3.5": "Тотал больше 3.5", "btts": "Обе забьют"}
    return pd.DataFrame([{"Рынок": names[k], "Вероятность": v["p"], "Проверка": badge(v["reliability"], rel)}
                         for k, v in pred["goal_markets"].items()])


def counts_table(pred: dict, rel: dict) -> pd.DataFrame:
    rows = []
    for target, entry in pred["counts"].items():
        for side in ("home", "away", "total"):
            e = entry.get(side)
            if not e:
                continue
            rows.append({"Показатель": TARGET_RU.get(target, target), "Сторона": SIDE_RU[side], "Ожидание": round(e["mu"], 2),
                         "Интервал 80%": f"{e['lo']:.0f}–{e['hi']:.0f}", "Модель": e["model"],
                         "Проверка": badge(e["reliability"], rel)})
    return pd.DataFrame(rows)


def over_tables(pred: dict, rel: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for target, entry in pred["counts"].items():
        tot = entry.get("total")
        if tot and tot.get("over"):
            out[TARGET_RU.get(target, target)] = pd.DataFrame(
                [{"Порог": f"больше {l}", "Вероятность": p, "Проверка": badge(tot["reliability"], rel)}
                 for l, p in tot["over"].items()])
    return out


def indicator_table(assess: dict) -> pd.DataFrame:
    return pd.DataFrame([{"": STATUS_ICON[i["status"]], "Индикатор": i["indicator"], "Значение": i["value"], "Почему важно": i["why"]}
                         for i in assess["indicators"]])


def versions_table(registry) -> pd.DataFrame:
    cur = registry.current_version()
    rows = []
    for m in registry.list_versions():
        td = m.get("train_data", {})
        rows.append({"Версия": m["version"], "Текущая": "✅" if m["version"] == cur else "", "Обучена (UTC)": m["trained_at_utc"],
                     "Данные до": td.get("last_date"), "Матчей": td.get("n_matches"),
                     "Решение": m.get("decision", {}).get("status", ""), "Причина": m.get("decision", {}).get("reason", "")})
    return pd.DataFrame(rows)


def performance_by_group(oof: pd.DataFrame, feats: pd.DataFrame, model: str, group: str,
                         baseline: str = "league_frequency", small_n: int = 20) -> pd.DataFrame:
    """Log loss of `model` (and baseline) per season or per team, with sample sizes. Frozen/out-of-sample predictions only."""
    keep = feats[["match_id", "season", "home", "away", "y_result"]]
    def losses(name):
        d = oof[oof["model"] == name].merge(keep, on="match_id")
        d["loss"] = M.per_match_log_loss(d["y_result"].to_numpy(), d[PROBS].to_numpy()) if len(d) else pd.Series(dtype=float)
        return d
    d = losses(model)
    if d.empty:
        return pd.DataFrame()
    b = losses(baseline) if baseline in set(oof["model"]) else None
    if group == "team":
        d = pd.concat([d.assign(team=d["home"]), d.assign(team=d["away"])])
        key = "team"
        if b is not None:
            b = pd.concat([b.assign(team=b["home"]), b.assign(team=b["away"])])
    else:
        key = "season"
    out = d.groupby(key).agg(n=("loss", "size"), log_loss=("loss", "mean"))
    if b is not None:
        out["baseline_log_loss"] = b.groupby(key)["loss"].mean()
        out["better_than_baseline"] = out["log_loss"] < out["baseline_log_loss"]
    out["small_sample"] = out["n"] < small_n
    return out.reset_index().sort_values(key)


_ACRONYMS = {"az", "psv", "nec", "pec", "rkc", "nac", "vvv", "ado", "fc", "sc", "fc"}


def team_label(name: str) -> str:
    """'psv eindhoven' -> 'PSV Eindhoven' (display only; ids stay normalized)."""
    return " ".join(w.upper() if w in _ACRONYMS else w.capitalize() for w in str(name).split())


def fmt_pct(df: pd.DataFrame, cols, digits: int = 1) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c] = out[c].map(lambda v: f"{v * 100:.{digits}f}%")
    return out


def reliability_overview(rel: dict) -> pd.DataFrame:
    rows = [{"Показатель": "Исход 1X2", "Хозяева": badge(rel["outcome_1x2"], rel), "Гости": "", "Всего": ""}]
    for t, name in TARGET_RU.items():
        r = rel[t]
        rows.append({"Показатель": name, "Хозяева": badge(r["home"], rel), "Гости": badge(r["away"], rel), "Всего": badge(r["total"], rel)})
    for k, v in rel["goal_markets"].items():
        rows.append({"Показатель": f"Рынок {k}", "Хозяева": badge(v, rel), "Гости": "", "Всего": ""})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ user-facing (plain language) helpers
def trust_summary(rel: dict) -> dict[str, list[str]]:
    """label -> list of plain phrases, e.g. {'supported': ['исход матча (1X2)', 'голы (хозяева, гости)']}."""
    out: dict[str, list[str]] = {"supported": [], "suggestive": [], "weak": [], "none": []}
    out[rel["outcome_1x2"]].append("исход матча (1X2)")
    for t, name in TARGET_RU.items():
        by_label: dict[str, list[str]] = {}
        for side in ("home", "away", "total"):
            by_label.setdefault(rel[t][side], []).append(SIDE_RU[side])
        for label, sides in by_label.items():
            out[label].append(f"{name.lower()} ({', '.join(sides)})")
    by_label = {}
    for k, v in rel["goal_markets"].items():
        by_label.setdefault(v, []).append(k)
    for label in by_label:
        out[label].append("тоталы голов и «обе забьют»")
    return out


def _team_pair(d):
    return f"хозяева {d['home']} / гости {d['away']}"


def user_reliability(assess: dict) -> tuple[str, list[str]]:
    """Plain-Russian headline and bullet reasons for non-green indicators."""
    head = {"ok": "🟢 Прогноз можно использовать как ориентир",
            "warn": "🟡 Прогноз можно использовать с оговорками",
            "insufficient": "🔴 Недостаточно уверенности: на этот прогноз полагаться не следует"}[assess["overall"]]
    bullets = []
    for i in assess["indicators"]:
        if i["status"] == "ok":
            continue
        d, k = i.get("detail") or {}, i["key"]
        if k == "history":
            bullets.append("У одной из команд очень мало матчей в данных (новичок лиги): оценка её силы ненадёжна."
                           if i["status"] == "bad" else "У одной из команд мало истории (меньше 20 матчей): оценка силы менее точна.")
        elif k == "disagreement":
            bullets.append(f"Две модели заметно расходятся в вероятностях исхода (до {d.get('max_diff', 0):.0%}): оценка менее устойчива.")
        elif k == "completeness":
            bullets.append("В последних матчах команд не хватает части статистики.")
        elif k == "drift":
            if d:
                more = "больше" if d["recent_mean"] > d["train_mean"] else "меньше"
                bullets.append(f"Сейчас в лиге забивают заметно {more} обычного ({d['recent_mean']:.2f} против {d['train_mean']:.2f} гола за матч): "
                               "прогнозы по голам могут быть смещены.")
            else:
                bullets.append("Недостаточно данных, чтобы проверить, не изменилась ли результативность лиги.")
        elif k == "stale":
            bullets.append(f"После последнего обучения сыграно {d.get('n', '?')} матчей: модель стоит обновить.")
        elif k == "reliability":
            bullets.append("Для исхода матча качество прогноза не подтверждено проверкой.")
    return head, bullets


_IND_RU = {"history": "История команд", "disagreement": "Согласие двух моделей", "completeness": "Полнота статистики",
           "drift": "Изменение результативности лиги", "stale": "Актуальность модели", "reliability": "Проверка исхода матча"}
_WHY_RU = {
    "history": "Средние показатели и рейтинг команды ненадёжны, если матчей в данных мало (новички лиги).",
    "disagreement": "Две независимые модели должны давать близкие вероятности; большая разница - признак неустойчивой оценки.",
    "completeness": "Для расчёта нужны удары, угловые и фолы обеих команд в последних матчах.",
    "drift": "Если лига стала забивать заметно больше или меньше, чем в данных обучения, прогнозы смещаются.",
    "stale": "Модель не знает о матчах, сыгранных после её обучения.",
    "reliability": "Результат однократной проверки на отложенном сезоне. Даже подтверждённый прогноз не доказал превосходства над коэффициентами букмекеров.",
}


def reliability_table_ru(assess: dict, rel: dict) -> pd.DataFrame:
    rows = []
    for i in assess["indicators"]:
        d, k = i.get("detail") or {}, i["key"]
        value = {"history": lambda: _team_pair(d) + " матчей" if d else i["value"],
                 "disagreement": lambda: f"{d['max_diff']:.1%}",
                 "completeness": lambda: f"хозяева {d['home']:.0%} / гости {d['away']:.0%}",
                 "drift": lambda: f"{d['recent_mean']:.2f} против {d['train_mean']:.2f} гола за матч" if d else "нет данных",
                 "stale": lambda: str(d["n"]),
                 "reliability": lambda: badge(d["label"], rel)}[k]()
        rows.append({"": STATUS_ICON[i["status"]], "Показатель": _IND_RU[k], "Значение": value, "Что это значит": _WHY_RU[k]})
    return pd.DataFrame(rows)


def outcome_validation_summary(fo: pd.DataFrame | None, primary: str = "logreg", base: str = "league_frequency") -> dict | None:
    """Headline numbers from the final-test outcome table."""
    if fo is None or not {primary, base} <= set(fo["model"]):
        return None
    a, b = fo[fo["model"] == primary].iloc[0], fo[fo["model"] == base].iloc[0]
    return {"n": int(a["n"]), "accuracy": float(a["accuracy"]), "base_accuracy": float(b["accuracy"]),
            "log_loss": float(a["log_loss"]), "base_log_loss": float(b["log_loss"])}


def counts_validation_table(fc: pd.DataFrame | None, rel: dict) -> pd.DataFrame | None:
    """Model MAE vs league-mean MAE per quantity/side from the final-test counts table."""
    if fc is None:
        return None
    rows = []
    for (target, side), g in fc.groupby(["target", "side"]):
        ch, ref = g[g["role"] == "chosen"], g[g["role"] == "reference"]
        if ch.empty or ref.empty or target not in rel:
            continue
        m, r = float(ch["mae"].iloc[0]), float(ref["mae"].iloc[0])
        rows.append({"Показатель": TARGET_RU.get(target, target), "Сторона": SIDE_RU[side], "Ошибка модели": round(m, 2),
                     "Ошибка простой средней": round(r, 2), "Улучшение": f"{(r - m) / r:+.0%}",
                     "Проверка": badge(rel[target][side], rel)})
    if not rows:
        return None
    order = {v: i for i, v in enumerate(TARGET_RU.values())}
    df = pd.DataFrame(rows)
    return df.sort_values("Показатель", key=lambda s: s.map(order)).reset_index(drop=True)
