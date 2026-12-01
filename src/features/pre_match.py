"""Leak-free pre-match features.

Matches are processed in chronological order, one calendar day at a time: features for every match
of a day are computed from state built ONLY from earlier days, then the day's finished results update
the state. A match therefore never sees its own result, nor any same-day or later match.

Known limitations (documented, not hidden): league matches only (no cup / European fixtures, so rest
days and congestion are understated for clubs playing in Europe); no referee, lineup or xG features
(not available in the historical source); Elo constants are fixed, untuned assumptions.
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

FEATURE_SCHEMA_VERSION = "1.0"
SHRINK_K = 3.0          # pseudo-matches of league average blended into every team average
EWM_HALF_LIFE = 5.0     # in matches
ELO_START, ELO_NEW, ELO_K, ELO_HFA, ELO_CARRY = 1500.0, 1450.0, 20.0, 60.0, 0.75
REST_CAP_DAYS = 14

METRICS = ["gf", "ga", "shots", "shots_against", "sot", "sot_against", "corners",
           "corners_against", "fouls", "yellow", "red", "pts"]
RATE_METRICS = ["win", "draw", "loss"]
RATE_VARIANTS = ("w10", "season")
DIFF_METRICS = ["gf", "ga", "pts", "shots", "sot", "corners", "fouls", "yellow"]
DIFF_VARIANTS = ["w10", "ewm", "season", "venue10"]

ID_COLS = ["match_id", "date_utc", "season", "home", "away", "match_status"]
STAT_TARGETS = ["shots", "shots_on_target", "corners", "fouls", "yellow_cards", "red_cards"]
NAN = float("nan")


def _val(r, key):
    v = r.get(key)
    return NAN if v is None or pd.isna(v) else float(v)


def _records(r):
    """Two per-team records (home, away) from one finished match row."""
    out = {}
    for side, opp in (("home", "away"), ("away", "home")):
        gf, ga = _val(r, f"{side}_goals"), _val(r, f"{opp}_goals")
        out[side] = {
            "gf": gf, "ga": ga,
            "shots": _val(r, f"{side}_shots"), "shots_against": _val(r, f"{opp}_shots"),
            "sot": _val(r, f"{side}_shots_on_target"), "sot_against": _val(r, f"{opp}_shots_on_target"),
            "corners": _val(r, f"{side}_corners"), "corners_against": _val(r, f"{opp}_corners"),
            "fouls": _val(r, f"{side}_fouls"), "yellow": _val(r, f"{side}_yellow_cards"),
            "red": _val(r, f"{side}_red_cards"),
            "pts": 3.0 if gf > ga else (1.0 if gf == ga else 0.0),
            "win": float(gf > ga), "draw": float(gf == ga), "loss": float(gf < ga),
            "season": r["season"], "date": date.fromisoformat(r["date_utc"][:10]),
            "was_home": side == "home",
        }
    return out


def _shrunk(vals, prior, k, weights=None):
    """(sum(w*v) + k*prior) / (sum(w) + k) over non-missing values. With no history -> prior."""
    num = den = 0.0
    for i, v in enumerate(vals):
        if not math.isnan(v):
            w = 1.0 if weights is None else weights[i]
            num += w * v
            den += w
    if math.isnan(prior):
        return num / den if den > 0 else NAN
    return (num + k * prior) / (den + k)


class _LeagueState:
    def __init__(self):
        self.sums = {g: {m: [0.0, 0] for m in METRICS + RATE_METRICS} for g in ("all", "home", "away")}

    def add(self, group, rec):
        for m, cell in self.sums[group].items():
            if not math.isnan(rec[m]):
                cell[0] += rec[m]
                cell[1] += 1

    def mean(self, group, m):
        s, n = self.sums[group][m]
        return s / n if n else NAN


def _side_features(prefix, hist, season, day, is_home, league, k):
    out = {}
    sets = {
        "w5": hist[-5:], "w10": hist[-10:], "w20": hist[-20:],
        "season": [r for r in hist if r["season"] == season],
        "venue10": [r for r in hist if r["was_home"] == is_home][-10:],
    }
    tail = hist[-40:]
    ages = [0.5 ** ((len(tail) - 1 - i) / EWM_HALF_LIFE) for i in range(len(tail))]
    for m in METRICS + RATE_METRICS:
        is_rate = m in RATE_METRICS
        for v, rs in sets.items():
            if is_rate and v not in RATE_VARIANTS:
                continue
            group = ("home" if is_home else "away") if v == "venue10" else "all"
            out[f"{prefix}_{m}_{v}"] = _shrunk([r[m] for r in rs], league.mean(group, m), k)
        if not is_rate:
            out[f"{prefix}_{m}_ewm"] = _shrunk([r[m] for r in tail], league.mean("all", m), k, ages)
    out[f"{prefix}_n_prior"] = len(hist)
    out[f"{prefix}_n_season"] = len(sets["season"])
    out[f"{prefix}_rest_days"] = min((day - hist[-1]["date"]).days, REST_CAP_DAYS) if hist else NAN
    out[f"{prefix}_congestion14"] = sum(1 for r in hist[-6:] if (day - r["date"]).days <= 14)
    return out


class FeatureState:
    """Rolling state (team histories, league means, Elo, H2H). Advanced one calendar day at a time."""

    def __init__(self, first_season: str, shrink_k: float = SHRINK_K):
        self.first_season, self.k = first_season, shrink_k
        self.hist: dict[str, list] = {}
        self.h2h: dict[tuple, list] = {}
        self.elo: dict[str, float] = {}
        self.last_season: dict[str, str] = {}
        self.league = _LeagueState()
        self.last_day: date | None = None      # last day that contained a FINISHED match

    def _elo_for(self, team, season, commit=True):
        if team not in self.elo:
            v = ELO_START if season == self.first_season else ELO_NEW
            if commit:
                self.elo[team], self.last_season[team] = v, season
            return v
        if self.last_season[team] != season:
            v = ELO_START + ELO_CARRY * (self.elo[team] - ELO_START)
            if commit:
                self.elo[team], self.last_season[team] = v, season
            return v
        return self.elo[team]

    def features(self, r: dict, day: date, commit: bool = True) -> dict:
        h, a, season = r["home"], r["away"], r["season"]
        hh, ah = self.hist.get(h, []), self.hist.get(a, [])
        eh, ea = self._elo_for(h, season, commit), self._elo_for(a, season, commit)
        meet = self.h2h.get(tuple(sorted((h, a))), [])[-5:]
        gds = [(hg - ag) if mh == h else (ag - hg) for mh, hg, ag in meet]
        f = {c: r.get(c) for c in ID_COLS}
        f.update(_side_features("h", hh, season, day, True, self.league, self.k))
        f.update(_side_features("a", ah, season, day, False, self.league, self.k))
        for m in DIFF_METRICS:
            for v in DIFF_VARIANTS:
                f[f"d_{m}_{v}"] = f[f"h_{m}_{v}"] - f[f"a_{m}_{v}"]
        f.update({"h_elo": eh, "a_elo": ea, "d_elo": eh - ea,
                  "h2h_n": len(gds), "h2h_gd": sum(gds) / (len(gds) + 3.0)})
        hg_, ag_ = r.get("home_goals"), r.get("away_goals")
        finished = r.get("match_status") == "FINISHED" and pd.notna(hg_) and pd.notna(ag_)
        f["y_home_goals"], f["y_away_goals"] = (hg_, ag_) if finished else (NAN, NAN)
        f["y_result"] = ("H" if hg_ > ag_ else "D" if hg_ == ag_ else "A") if finished else None
        for s_ in STAT_TARGETS:
            f[f"y_home_{s_}"] = r.get(f"home_{s_}") if finished else NAN
            f[f"y_away_{s_}"] = r.get(f"away_{s_}") if finished else NAN
        return f

    def update(self, r: dict, eh: float, ea: float, day: date) -> None:
        recs = _records(r)
        h, a = r["home"], r["away"]
        self.hist.setdefault(h, []).append(recs["home"])
        self.hist.setdefault(a, []).append(recs["away"])
        for side in ("home", "away"):
            self.league.add("all", recs[side])
            self.league.add(side, recs[side])
        self.h2h.setdefault(tuple(sorted((h, a))), []).append((h, r["home_goals"], r["away_goals"]))
        gd = r["home_goals"] - r["away_goals"]
        s_ = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0)
        exp = 1.0 / (1.0 + 10 ** (-(eh + ELO_HFA - ea) / 400.0))
        mult = 1.0 if abs(gd) <= 1 else (1.5 if abs(gd) == 2 else (11 + abs(gd)) / 8.0)
        delta = ELO_K * mult * (s_ - exp)
        self.elo[h] += delta
        self.elo[a] -= delta
        self.last_day = day if self.last_day is None else max(self.last_day, day)


def build_state(wide: pd.DataFrame, shrink_k: float = SHRINK_K):
    """Returns (features DataFrame, final FeatureState). Features use only strictly earlier days."""
    if wide.empty:
        return pd.DataFrame(columns=ID_COLS), None
    df = wide.sort_values(["date_utc", "match_id"]).reset_index(drop=True)
    state = FeatureState(df["season"].min(), shrink_k)
    rows = []
    df["_day"] = df["date_utc"].str[:10]
    for day_str, day_df in df.groupby("_day", sort=True):
        day = date.fromisoformat(day_str)
        pending = []
        for r in day_df.to_dict("records"):
            f = state.features(r, day, commit=True)
            rows.append(f)
            if r.get("match_status") == "FINISHED" and pd.notna(r.get("home_goals")) and pd.notna(r.get("away_goals")):
                pending.append((r, f["h_elo"], f["a_elo"]))
        for r, eh, ea in pending:        # state update only after the whole day's features exist
            state.update(r, eh, ea, day)
    return pd.DataFrame(rows), state


def build_features(wide: pd.DataFrame, shrink_k: float = SHRINK_K) -> pd.DataFrame:
    """wide: output of src.data.validation.load_wide. Returns one row per match (finished or scheduled)."""
    return build_state(wide, shrink_k)[0]


def season_of(date_str: str) -> str:
    y, m = int(date_str[:4]), int(date_str[5:7])
    start = y if m >= 7 else y - 1
    return f"{start}/{str(start + 1)[2:]}"


def fixture_features(state: FeatureState, home: str, away: str, date_str: str) -> pd.DataFrame:
    """Features for a hypothetical future match from the CURRENT state (does not modify it).
    The date must be after the last finished match: a past date would leak later results."""
    day = date.fromisoformat(date_str[:10])
    if state.last_day is not None and day <= state.last_day:
        raise ValueError(f"Fixture date {day} must be after the last finished match ({state.last_day}); "
                         "using the current state for an earlier date would leak later results.")
    if home == away:
        raise ValueError("Home and away team must differ.")
    r = {"match_id": f"FIXTURE-{date_str[:10]}-{home}-{away}", "date_utc": f"{date_str[:10]}T12:00:00Z",
         "season": season_of(date_str), "home": home, "away": away, "match_status": "SCHEDULED"}
    return pd.DataFrame([state.features(r, day, commit=False)])


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if c not in ID_COLS and not c.startswith("y_")]
