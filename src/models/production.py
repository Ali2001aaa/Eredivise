"""Production training: the frozen selection (config/final_selection.json) refit on ALL eligible finished matches.
Allowed only after the one-shot final test has been run (lock file present), because it uses the held-out seasons."""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings
from src.evaluation import metrics as M
from src.evaluation import phase3 as P
from src.evaluation.walk_forward import eligible_pool, run_blocks
from src.features.pre_match import FEATURE_SCHEMA_VERSION, feature_columns
from src.models import baselines as B
from src.models import counts_advanced as C
from src.models.dixon_coles import DixonColes
from src.models.registry import ModelRegistry

SEED = B.SEED
MIN_NEW_MATCHES = 30        # new matches needed to compare a challenger with the champion
GATE_WINDOW = 150           # most recent matches used by the sanity gate
PRODUCTION_SEASONS = ("2025/26", "2026/27")


class FinalTestNotRun(RuntimeError):
    pass


def production_pool(feats: pd.DataFrame) -> pd.DataFrame:
    """Everything eligible: finished, enough history, not warm-up (held-out seasons ARE allowed here)."""
    return eligible_pool(feats, allow_held_out=PRODUCTION_SEASONS)


def _wide_cols(feats):
    return C.advanced_feature_columns(feature_columns(feats))


def final_lock_path(lock_path=None) -> Path:
    return Path(lock_path) if lock_path else settings.MODELS_DIR / "final_test.lock"


def train_bundle(feats: pd.DataFrame, selection: dict, require_lock: bool = True, lock_path=None):
    if require_lock and not final_lock_path(lock_path).exists():
        raise FinalTestNotRun("Production training uses the held-out seasons; run scripts.run_final_test first.")
    pool = production_pool(feats)
    if pool.empty:
        raise ValueError("No eligible finished matches to train on.")
    last = pool["date_utc"].str[:10].max()
    ref = (pd.Timestamp(last) + timedelta(days=1)).strftime("%Y-%m-%d")
    np.random.seed(SEED)
    bundle = {"logreg": B.LogRegOutcome().fit(pool),
              "dixon_coles": DixonColes().fit(pool, ref_date=ref),
              "counts": {}, "selection": selection, "feature_schema_version": FEATURE_SCHEMA_VERSION}
    specs = P.count_specs(_wide_cols(feats), include_catboost=False)
    for target, name in selection["counts"].items():
        bundle["counts"][target] = specs[name]().fit(pool, target)
    meta = {
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_data": {"first_date": pool["date_utc"].str[:10].min(), "last_date": last, "n_matches": int(len(pool)),
                       "seasons": sorted(pool["season"].unique()),
                       "warmup_used_for_features_only": [s for s in settings.WARMUP_SEASONS if s in set(feats["season"])]},
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "selection_sha256": hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest(),
        "random_seed": SEED,
        "models": {"outcome_primary": selection["outcome"]["primary"], "outcome_secondary": "dixon_coles",
                   "counts": selection["counts"]},
        "libraries": _lib_versions(),
    }
    return bundle, meta


def _lib_versions():
    import scipy, sklearn
    return {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}


# ------------------------------------------------------------------ gates
def _fp_logreg(tr, bl):
    return pd.DataFrame(B.LogRegOutcome().fit(tr).predict_proba(bl), columns=P.PROB_COLS)


def _fp_base(tr, bl):
    return pd.DataFrame(B.LeagueFrequencyOutcome().fit(tr).predict_proba(bl), columns=P.PROB_COLS)


def sanity_gate(feats: pd.DataFrame, window: int = GATE_WINDOW, min_train: int = 200) -> dict:
    """Expanding-window check on the most recent matches: the primary model must still beat the league-frequency
    baseline out-of-sample (point estimate). Uses only data strictly before each block."""
    pool = production_pool(feats).sort_values("date_utc")
    ev = pool.tail(window)
    out = run_blocks(pool, ev, {"logreg": _fp_logreg, "base": _fp_base}, 28, min_train)
    lr, base = out["logreg"], out["base"]
    if lr.empty:
        return {"passes": False, "reason": "not enough data for the sanity gate", "n": 0}
    y = feats.loc[lr.index, "y_result"].to_numpy()
    l1 = M.per_match_log_loss(y, lr[P.PROB_COLS].to_numpy())
    l0 = M.per_match_log_loss(y, base.loc[lr.index, P.PROB_COLS].to_numpy())
    return {"passes": bool(l1.mean() < l0.mean()), "n": int(len(y)),
            "window_first": feats.loc[lr.index, "date_utc"].min()[:10], "window_last": feats.loc[lr.index, "date_utc"].max()[:10],
            "logreg_log_loss": float(l1.mean()), "baseline_log_loss": float(l0.mean()),
            "bootstrap_vs_baseline": M.paired_bootstrap(l1, l0)}


def compare_to_champion(feats: pd.DataFrame, champion_bundle, champion_meta: dict, min_new: int = MIN_NEW_MATCHES,
                        min_train: int = 200) -> dict:
    """Champion (frozen at its training date) vs challenger (walk-forward refit) on matches the champion never saw."""
    if champion_meta.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        return {"status": "schema_changed", "detail": "Feature schema differs; models are not comparable."}
    pool = production_pool(feats).sort_values("date_utc")
    new = pool[pool["date_utc"].str[:10] > champion_meta["train_data"]["last_date"]]
    if len(new) < min_new:
        return {"status": "insufficient_new_matches", "n_new": int(len(new)), "needed": min_new}
    champ = champion_bundle["logreg"].predict_proba(new)
    chall = run_blocks(pool, new, {"logreg": _fp_logreg}, 28, min_train)["logreg"]
    if chall.empty:
        return {"status": "insufficient_new_matches", "n_new": int(len(new)), "needed": min_new}
    idx = chall.index
    y = feats.loc[idx, "y_result"].to_numpy()
    pos = new.index.get_indexer(idx)
    lc = M.per_match_log_loss(y, champ[pos])
    lh = M.per_match_log_loss(y, chall[P.PROB_COLS].to_numpy())
    b = M.paired_bootstrap(lh, lc)
    return {"status": "challenger_significantly_worse" if b["ci_low"] > 0 else "ok", "n_new": int(len(idx)),
            "champion_log_loss": float(lc.mean()), "challenger_log_loss": float(lh.mean()), "bootstrap": b}


def retrain(feats: pd.DataFrame, selection: dict, registry: ModelRegistry, force: bool = False,
            require_lock: bool = True, lock_path=None) -> dict:
    """Train a candidate, save it as a NEW immutable version, and promote only if the gates allow it."""
    bundle, meta = train_bundle(feats, selection, require_lock, lock_path)
    meta["gate"] = {"sanity": sanity_gate(feats)}
    champ_v = registry.current_version()
    decision = {"promoted": False, "status": "", "reason": ""}
    if not meta["gate"]["sanity"].get("passes", False):
        decision.update(status="rejected_sanity", reason="Candidate does not beat the league-frequency baseline on the most recent matches.")
    elif champ_v is None:
        decision.update(promoted=True, status="first_model", reason="No champion yet; sanity gate passed.")
    else:
        champ_bundle, champ_meta = registry.load(champ_v)
        cmp_ = compare_to_champion(feats, champ_bundle, champ_meta)
        meta["gate"]["comparison"] = cmp_
        st = cmp_["status"]
        if st == "ok":
            decision.update(promoted=True, status="promoted", reason="Challenger is not significantly worse than the champion on new matches.")
        elif st == "challenger_significantly_worse":
            decision.update(status="kept_champion", reason="Challenger is significantly worse than the champion on new matches.")
        elif st == "insufficient_new_matches":
            decision.update(status="kept_champion", reason=f"Only {cmp_['n_new']} new matches (< {cmp_['needed']}); not enough evidence to replace the champion.")
        else:
            decision.update(status="kept_champion", reason=cmp_.get("detail", st))
        if force and not decision["promoted"] and meta["gate"]["sanity"].get("passes"):
            decision.update(promoted=True, status="forced", reason=decision["reason"] + " (promoted by force)")
    version = registry.save(bundle, {**meta, "promoted": decision["promoted"], "decision": decision})
    if decision["promoted"]:
        registry.promote(version, decision["status"])
    decision["version"] = version
    return decision
