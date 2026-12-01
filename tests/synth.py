"""SYNTHETIC league generator for tests only. Never used by the app, never mixed with real data.
Seasons 2021/22..2024/25, 8 teams, double round robin; from season 2 team T8 is replaced by 'NEW' (a promoted team)."""
import io
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.data import database as db
from src.data.ingestion import ingest
from src.data.providers import RawSeasonFile
from src.data.validation import load_wide

HEADER = "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HS,AS,HST,AST,HF,AF,HC,AC,HY,AY,HR,AR"
SEASONS = ["2021/22", "2022/23", "2023/24", "2024/25"]


def _rounds(teams):
    t = list(teams)
    n = len(t)
    out = []
    for _ in range(n - 1):
        out.append([(t[i], t[n - 1 - i]) for i in range(n // 2)])
        t = [t[0]] + [t[-1]] + t[1:-1]
    return out


def season_csv(season, seed):
    rng = np.random.default_rng(seed)
    start_year = int(season[:4])
    teams = [f"T{i}" for i in range(1, 9)] if season == SEASONS[0] else [f"T{i}" for i in range(1, 8)] + ["NEW"]
    att = {t: rng.normal(0, 0.25) for t in teams}
    dfn = {t: rng.normal(0, 0.25) for t in teams}
    rounds = _rounds(teams)
    fixtures = rounds + [[(b, a) for a, b in r] for r in rounds]
    lines = [HEADER]
    d0 = date(start_year, 8, 14)
    for ri, rnd in enumerate(fixtures):
        day = d0 + timedelta(days=7 * ri)
        for h, a in rnd:
            hg = rng.poisson(np.exp(0.3 + att[h] - dfn[a])); ag = rng.poisson(np.exp(0.1 + att[a] - dfn[h]))
            hs, as_ = hg + rng.poisson(10), ag + rng.poisson(8)
            hst, ast = min(hs, hg + rng.poisson(3)), min(as_, ag + rng.poisson(2))
            ftr = "H" if hg > ag else "D" if hg == ag else "A"
            lines.append(",".join(map(str, ["N1", day.strftime("%d/%m/%Y"), "15:00", h, a, hg, ag, ftr, 0, 0,
                                            hs, as_, hst, ast, rng.poisson(12), rng.poisson(12),
                                            rng.poisson(5), rng.poisson(4), rng.poisson(2), rng.poisson(2),
                                            int(rng.random() < .05), int(rng.random() < .05)])))
    return "\n".join(lines) + "\n"


def raw_file(season, seed):
    text = season_csv(season, seed)
    df = pd.read_csv(io.StringIO(text), dtype=str)
    return RawSeasonFile(season, df, "synthetic-test", "memory", "0" * 64, len(text), "2026-01-01T00:00:00Z")


def synthetic_wide(seasons=SEASONS):
    conn = db.connect(":memory:")
    db.init_db(conn)
    for i, s in enumerate(seasons):
        ingest(conn, raw_file(s, 100 + i), "synth", aliases={})
    return load_wide(conn)
