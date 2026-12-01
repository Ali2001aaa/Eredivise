"""Read bookmaker odds from the RAW football-data.co.uk CSVs already downloaded in Phase 1.
Used only as a benchmark for model evaluation (not as a model input). Column names are matched against a
preference list; the triple actually used per season is reported, nothing is guessed."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import settings
from src.data.ingestion import load_aliases, make_match_id, normalize_team_name

# (home, draw, away) column names. Closing odds first.
ODDS_SOURCES = {
    "pinnacle_closing": ("PSCH", "PSCD", "PSCA"),
    "market_avg_closing": ("AvgCH", "AvgCD", "AvgCA"),
    "bet365_closing": ("B365CH", "B365CD", "B365CA"),
    "pinnacle": ("PSH", "PSD", "PSA"),
    "market_avg": ("AvgH", "AvgD", "AvgA"),
    "bet365": ("B365H", "B365D", "B365A"),
}
ODDS_TRIPLES = list(ODDS_SOURCES.values())
_CLOSING = list(ODDS_SOURCES.values())[:3]


def latest_raw_file(raw_dir: Path, season: str) -> Path | None:
    d = Path(raw_dir) / "football_data_co_uk"
    files = sorted(d.glob(f"{settings.DIVISION_CODE}_{settings.season_code(season)}_*.csv")) if d.exists() else []
    return files[-1] if files else None


def _valid_rows(df: pd.DataFrame, triple) -> pd.Series:
    o = df[list(triple)].apply(pd.to_numeric, errors="coerce")
    return (o > 1.0).all(axis=1)


def parse_odds(raw_df: pd.DataFrame, season: str, aliases: dict | None = None, source: str = "auto"):
    """Returns (DataFrame[match_id, season, odds_h, odds_d, odds_a, odds_cols], triple_used) or (None, None).
    source='auto': among the closing-odds columns present (opening odds only if no closing columns exist) pick the
    triple with the MOST valid rows, ties broken by the order of ODDS_SOURCES. A named source uses only that triple."""
    aliases = aliases if aliases is not None else load_aliases()
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if not {"Date", "HomeTeam", "AwayTeam"} <= set(df.columns):
        return None, None
    if source == "auto":
        present = [t for t in _CLOSING if all(c in df.columns for c in t)] or \
                  [t for t in ODDS_TRIPLES[3:] if all(c in df.columns for c in t)]
        triple = max(present, key=lambda t: (int(_valid_rows(df, t).sum()), -present.index(t))) if present else None
    else:
        t = ODDS_SOURCES[source]
        triple = t if all(c in df.columns for c in t) else None
    if triple is None:
        return None, None
    d = pd.to_datetime(df["Date"], format="mixed", dayfirst=True, errors="coerce")
    ok = d.notna() & df["HomeTeam"].notna() & df["AwayTeam"].notna()
    df, d = df[ok], d[ok]
    hn = df["HomeTeam"].str.strip().map(lambda x: normalize_team_name(x, aliases))
    an = df["AwayTeam"].str.strip().map(lambda x: normalize_team_name(x, aliases))
    ids = [make_match_id(season, k, h, a) for k, h, a in zip(d.dt.strftime("%Y-%m-%d"), hn, an)]
    odds = df[list(triple)].apply(pd.to_numeric, errors="coerce")
    odds.columns = ["odds_h", "odds_d", "odds_a"]
    odds = odds.where(odds > 1.0)  # decimal odds must exceed 1
    out = odds.assign(match_id=ids, season=season, odds_cols="/".join(triple))
    return out.drop_duplicates("match_id", keep="first").reset_index(drop=True), triple


def load_odds(raw_dir: Path, seasons, source: str = "auto") -> tuple[pd.DataFrame, dict]:
    frames, used = [], {}
    for s in seasons:
        f = latest_raw_file(raw_dir, s)
        if f is None:
            used[s] = "no raw file"
            continue
        raw = pd.read_csv(f, encoding="utf-8-sig", dtype=str)
        o, triple = parse_odds(raw, s, source=source)
        if o is None:
            used[s] = "no usable odds columns" if source == "auto" else f"{source}: columns not in file"
            continue
        used[s] = f"{'/'.join(triple)} ({int(o[['odds_h', 'odds_d', 'odds_a']].notna().all(axis=1).sum())}/{len(o)} matches)"
        frames.append(o)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), used


def implied_probabilities(odds_h, odds_d, odds_a):
    """Proportional (multiplicative) margin removal. Returns (probs[n,3] in H,D,A order, overround)."""
    raw = 1.0 / np.column_stack([odds_h, odds_d, odds_a]).astype(float)
    over = raw.sum(axis=1)
    return raw / over[:, None], over - 1.0
