"""Expanding-window walk-forward validation.

For every block of `step_days` days inside the evaluation seasons, models are refit on all eligible FINISHED
matches strictly BEFORE the block start and then predict the block. Training never includes warm-up seasons,
held-out seasons (2025/26, 2026/27) or the block itself.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from config.settings import WARMUP_SEASONS
from src.evaluation.backtesting import HELD_OUT_SEASONS, MIN_HISTORY


FINAL_TEST_SEASON = "2025/26"


def eligible_pool(feats: pd.DataFrame, allow_held_out=()) -> pd.DataFrame:
    """Finished matches with enough history for both teams, excluding warm-up and held-out seasons
    (except those explicitly allowed, which only the one-shot final test does for 2025/26)."""
    locked = set(WARMUP_SEASONS) | (HELD_OUT_SEASONS - set(allow_held_out))
    ok = (feats["y_result"].notna() & (feats["h_n_prior"] >= MIN_HISTORY) & (feats["a_n_prior"] >= MIN_HISTORY)
          & ~feats["season"].isin(locked))
    return feats[ok]


def make_blocks(dates: pd.Series, step_days: int):
    """Contiguous [start, end) day windows covering all dates."""
    days = sorted(set(d[:10] for d in dates))
    if not days:
        return []
    start, last = date.fromisoformat(days[0]), date.fromisoformat(days[-1])
    blocks = []
    while start <= last:
        end = start + timedelta(days=step_days)
        blocks.append((start.isoformat(), end.isoformat()))
        start = end
    return blocks


def walk_forward(feats: pd.DataFrame, eval_seasons, fit_predict_fns: dict, step_days: int = 28,
                 min_train: int = 200, unlock_final_test: bool = False) -> dict[str, pd.DataFrame]:
    """fit_predict_fns: name -> f(train_df, block_df) -> DataFrame indexed like block_df.
    Returns name -> concatenated out-of-sample predictions (index = feats index)."""
    if unlock_final_test:
        if list(eval_seasons) != [FINAL_TEST_SEASON]:
            raise ValueError(f"unlock_final_test only permits evaluating exactly [{FINAL_TEST_SEASON!r}].")
        allow = (FINAL_TEST_SEASON,)          # 2026/27 and warm-up seasons stay locked
    else:
        bad = set(eval_seasons) & (HELD_OUT_SEASONS | set(WARMUP_SEASONS))
        if bad:
            raise ValueError(f"Evaluation seasons {sorted(bad)} are locked (held-out or warm-up).")
        allow = ()
    pool = eligible_pool(feats, allow)
    evalset = pool[pool["season"].isin(eval_seasons)]
    return run_blocks(pool, evalset, fit_predict_fns, step_days, min_train)


def run_blocks(pool: pd.DataFrame, evalset: pd.DataFrame, fit_predict_fns: dict, step_days: int = 28,
               min_train: int = 200) -> dict[str, pd.DataFrame]:
    """Core loop with NO season locks: callers (walk_forward, production gates) own the choice of pool/evalset.
    Each block is predicted by models fit on pool rows from strictly earlier days."""
    out: dict[str, list] = {k: [] for k in fit_predict_fns}
    for start, end in make_blocks(evalset["date_utc"], step_days):
        block = evalset[(evalset["date_utc"].str[:10] >= start) & (evalset["date_utc"].str[:10] < end)]
        if block.empty:
            continue
        train = pool[pool["date_utc"].str[:10] < start]   # strictly earlier days only
        if len(train) < min_train:
            continue
        assert train["date_utc"].max() < block["date_utc"].min()
        for name, fn in fit_predict_fns.items():
            pred = fn(train, block)
            pred.index = block.index
            out[name].append(pred)
    return {k: (pd.concat(v) if v else pd.DataFrame()) for k, v in out.items()}
