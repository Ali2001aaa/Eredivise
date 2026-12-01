"""Out-of-sample prediction history for the Historical Analysis / Odds pages.

Three periods, all genuinely out-of-sample (each block is predicted by models fit on matches strictly before it,
using the frozen model selection):
  validation_walk_forward  2023/24, 2024/25   (as in Phase 3)
  final_test_frozen        2025/26            (read from the locked one-shot predictions, never recomputed)
  live_monitoring          2026/27            (current season; needs the final-test lock because training uses held-out seasons)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.evaluation import final_test as FT
from src.evaluation import phase3 as P
from src.evaluation.walk_forward import eligible_pool, run_blocks
from src.features.pre_match import feature_columns
from src.models import baselines as B
from src.models import counts_advanced as C
from src.models.production import final_lock_path, production_pool

VALIDATION_SEASONS = ["2023/24", "2024/25"]
LIVE_SEASON = "2026/27"
OUTCOME_MODELS = ("league_frequency", "logreg", "dixon_coles")


def _count_fp(make, target):
    def fp(train, block):
        m = make().fit(train, target)
        mu = m.predict(block)
        out = pd.DataFrame({f"mu_{s}": mu[s] for s in ("home", "away", "total")})
        for s in ("home", "away", "total"):
            out[f"alpha_{s}"] = m.alpha[s]
        return out
    return fp


def predict_period(feats, selection, pool, evalset, period, step_days=28, count_step_days=56, min_train=200) -> dict:
    """Walk-forward predictions for `evalset` using only `pool` rows from strictly earlier days."""
    cols = [c for c in feature_columns(feats)]
    wide_cols = C.advanced_feature_columns(cols)
    fns = {k: v for k, v in P.outcome_fit_predicts(wide_cols).items() if k in OUTCOME_MODELS}
    oof = run_blocks(pool, evalset, fns, step_days, min_train)
    to_id = feats["match_id"]
    orows = []
    for name, p in oof.items():
        if p.empty:
            continue
        d = p[P.PROB_COLS].copy()
        d.insert(0, "model", name)
        d.insert(0, "match_id", to_id.loc[p.index].to_numpy())
        orows.append(d)
    specs = P.count_specs(wide_cols)
    crows = []
    for target, name in selection["counts"].items():
        pr = run_blocks(pool, evalset, {"m": _count_fp(specs[name], target)}, count_step_days, min_train)["m"]
        if pr.empty:
            continue
        pr = pr.copy()
        pr.insert(0, "dist", specs[name]().dist)
        pr.insert(0, "model", name)
        pr.insert(0, "target", target)
        pr.insert(0, "match_id", to_id.loc[pr.index].to_numpy())
        crows.append(pr)
    gm = selection["goal_markets"]
    mk = run_blocks(pool, evalset, {k: v for k, v in P.market_fit_predicts().items() if k in (gm["model"], gm["reference"])},
                    step_days, min_train)
    mrows = []
    for name, p in mk.items():
        if p.empty:
            continue
        d = p.copy()
        d.insert(0, "model", name)
        d.insert(0, "match_id", to_id.loc[p.index].to_numpy())
        mrows.append(d)
    out = {"outcome": pd.concat(orows, ignore_index=True) if orows else pd.DataFrame(),
           "counts": pd.concat(crows, ignore_index=True) if crows else pd.DataFrame(),
           "markets": pd.concat(mrows, ignore_index=True) if mrows else pd.DataFrame()}
    for k in out:
        if len(out[k]):
            out[k]["period"] = period
    return out


def _frozen(feats, selection, reports_dir, lock_path):
    preds = FT.load_predictions(feats, reports_dir, lock_path)      # verifies the SHA-256 of the frozen files
    chosen = selection["counts"]
    gm = selection["goal_markets"]
    o = preds["outcome"][preds["outcome"]["model"].isin(OUTCOME_MODELS)].reset_index(drop=True)
    c = preds["counts"]
    c = c[[chosen.get(t) == m for t, m in zip(c["target"], c["model"])]].reset_index(drop=True)
    m = preds["markets"][preds["markets"]["model"].isin([gm["model"], gm["reference"]])].reset_index(drop=True)
    out = {"outcome": o, "counts": c, "markets": m}
    for k in out:
        out[k] = out[k].drop(columns=["period"], errors="ignore").assign(period="final_test_frozen")
    return out


def build_history(feats: pd.DataFrame, selection: dict, reports_dir, lock_path=None, min_train=200) -> tuple[dict, list[str]]:
    """Returns (history frames, notes). 2025/26 and 2026/27 need the final-test lock; without it only validation is built."""
    notes, parts = [], []
    pool = eligible_pool(feats)
    ev = pool[pool["season"].isin(VALIDATION_SEASONS)]
    if len(ev):
        parts.append(predict_period(feats, selection, pool, ev, "validation_walk_forward", min_train=min_train))
    else:
        notes.append("No validation seasons found.")
    lock = final_lock_path(lock_path)
    if lock.exists():
        try:
            parts.append(_frozen(feats, selection, reports_dir, lock))
        except Exception as exc:                      # missing/modified frozen files must not be silently replaced
            notes.append(f"Final-test predictions not included: {exc}")
        pprod = production_pool(feats)
        live = pprod[pprod["season"] == LIVE_SEASON]
        if len(live):
            parts.append(predict_period(feats, selection, pprod, live, "live_monitoring", min_train=min_train))
    else:
        notes.append("Final-test lock missing: 2025/26 and 2026/27 history not built.")
    out = {k: pd.concat([p[k] for p in parts if len(p[k])], ignore_index=True) if parts else pd.DataFrame()
           for k in ("outcome", "counts", "markets")}
    return out, notes


def save_history(hist: dict, reports_dir) -> dict:
    d = Path(reports_dir)
    d.mkdir(parents=True, exist_ok=True)
    paths = {}
    for k, df in hist.items():
        p = d / f"history_{k}.csv"
        df.to_csv(p, index=False)
        paths[k] = str(p)
    return paths


def load_history(reports_dir) -> dict | None:
    d = Path(reports_dir)
    files = {k: d / f"history_{k}.csv" for k in ("outcome", "counts", "markets")}
    if not files["outcome"].exists():
        return None
    return {k: (pd.read_csv(f) if f.exists() else pd.DataFrame()) for k, f in files.items()}
