"""One-shot final historical test (season 2025/26).

Integrity rules implemented here:
  1. The model choice is read from config/final_selection.json (frozen before the test).
  2. Stage 1 (predict) fits and predicts WITHOUT computing or printing any performance number, saves the
     out-of-sample predictions, then writes a lock file. A second stage-1 run is refused.
  3. Stage 2 (report) only reads the frozen predictions. It can be re-run (e.g. after a reporting bug) but cannot
     change a single prediction.
Hypotheses (declared in advance, evaluated mechanically in `verdicts`):
  H1 primary 1X2 model beats the league-frequency baseline (CI of log-loss difference excludes 0)
  H2 no 1X2 model is claimed better than another unless its CI vs the primary excludes 0
  H3 the primary model is NOT expected to beat bookmaker closing odds
  H4 chosen count models beat the league-mean constant for shots, shots on target, corners and goals (home/away
     log score); no gain is expected for fouls/yellow/red or for TOTAL counts
  H5 Over/Under and BTTS from Dixon-Coles show no meaningful gain over the base rate
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import metrics as M
from src.evaluation import phase3 as P
from src.evaluation.walk_forward import FINAL_TEST_SEASON, walk_forward
from src.models import baselines as B
from src.models import counts_advanced as C
from src.models.calibration import reliability_figure

EVAL = [FINAL_TEST_SEASON]


class FinalTestAlreadyRun(RuntimeError):
    pass


def load_selection(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _paths(out_dir: Path):
    out_dir = Path(out_dir)
    return {k: out_dir / f"final_test_oof_{k}.csv" for k in ("outcome", "counts", "markets")}


# ------------------------------------------------------------------ stage 1
def run_predictions(feats: pd.DataFrame, selection: dict, out_dir, lock_path, step_days=28,
                    count_step_days=56, min_train=200) -> dict:
    lock_path = Path(lock_path)
    if lock_path.exists():
        info = json.loads(lock_path.read_text())
        raise FinalTestAlreadyRun(f"Final test predictions were frozen on {info['locked_at_utc']}; "
                                  "refitting is not allowed. Use the report stage.")
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    wide_cols = C.advanced_feature_columns([c for c in feats.columns if c not in
                                            ("match_id", "date_utc", "season", "home", "away", "match_status")
                                            and not c.startswith("y_")])
    oc = selection["outcome"]
    comps = list(oc["blend_components"])
    need = {oc["primary"], oc["reference"], *[m for m in oc["also_reported"] if m != "blend_equal"], *comps}
    if "catboost" in need and not C.HAS_CATBOOST:
        raise RuntimeError("The frozen blend includes catboost but it is not installed (pip install catboost).")
    all_fns = P.outcome_fit_predicts(wide_cols, include_catboost=("catboost" in need))
    fns = {k: v for k, v in all_fns.items() if k in need}
    oof = walk_forward(feats, EVAL, fns, step_days, min_train, unlock_final_test=True)
    if "blend_equal" in oc["also_reported"]:
        P.add_blend(oof, comps)
    rows = []
    for name, p in oof.items():
        df = p[P.PROB_COLS].copy()
        df.insert(0, "model", name)
        df.insert(0, "match_id", feats.loc[p.index, "match_id"].to_numpy())
        rows.append(df)
    pd.concat(rows).to_csv(_paths(out_dir)["outcome"], index=False)

    specs = P.count_specs(wide_cols, include_catboost=False)
    crows = []
    for target, chosen in selection["counts"].items():
        for name in dict.fromkeys([chosen, selection["count_reference"]]):
            pr = P.count_predictions(feats, EVAL, specs[name], target, count_step_days, min_train,
                                     unlock_final_test=True)
            pr = pr.copy()
            pr.insert(0, "dist", specs[name]().dist)
            pr.insert(0, "model", name)
            pr.insert(0, "target", target)
            pr.insert(0, "match_id", feats.loc[pr.index, "match_id"].to_numpy())
            crows.append(pr)
    pd.concat(crows).to_csv(_paths(out_dir)["counts"], index=False)

    gm = selection["goal_markets"]
    mfns = {k: v for k, v in P.market_fit_predicts().items() if k in (gm["model"], gm["reference"])}
    mk = walk_forward(feats, EVAL, mfns, step_days, min_train, unlock_final_test=True)
    mrows = []
    for name, p in mk.items():
        df = p.copy()
        df.insert(0, "model", name)
        df.insert(0, "match_id", feats.loc[p.index, "match_id"].to_numpy())
        mrows.append(df)
    pd.concat(mrows).to_csv(_paths(out_dir)["markets"], index=False)

    paths = _paths(out_dir)
    lock = {"locked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "selection_sha256": hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest(),
            "files": {k: {"path": str(v), "sha256": _sha(v)} for k, v in paths.items()},
            "n_matches_predicted": int(len(oof[oc["primary"]]))}
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock, indent=2))
    return lock


# ------------------------------------------------------------------ stage 2
def load_predictions(feats: pd.DataFrame, out_dir, lock_path):
    lock = json.loads(Path(lock_path).read_text())
    paths = _paths(out_dir)
    for k, info in lock["files"].items():          # frozen predictions must be byte-identical
        if _sha(paths[k]) != info["sha256"]:
            raise RuntimeError(f"Frozen prediction file {paths[k]} was modified after the lock.")
    to_idx = pd.Series(feats.index, index=feats["match_id"])
    out = {}
    for k, path in paths.items():
        df = pd.read_csv(path)
        df.index = to_idx.loc[df["match_id"]].to_numpy()
        out[k] = df
    return out


def _outcome_dict(df):
    return {m: g[P.PROB_COLS] for m, g in df.groupby("model")}


def report(feats, selection, preds, odds, out_dir=None, odds_alt=None) -> dict:
    oc = selection["outcome"]
    oof = _outcome_dict(preds["outcome"])
    T = {}
    s = P.summarize_outcome(oof, feats)
    T["outcome"] = s[s.season == "ALL"].drop(columns="season").sort_values("log_loss").reset_index(drop=True)
    T["outcome_bootstrap"] = pd.concat([
        P.bootstrap_vs_references(oof, feats, refs=(oc["reference"],)),
        P.bootstrap_vs_references({k: v for k, v in oof.items() if k in [oc["primary"], *oc["also_reported"]]},
                                  feats, refs=(oc["primary"],))], ignore_index=True)
    prim = oof[oc["primary"]]
    y = feats.loc[prim.index, "y_result"].to_numpy()
    T["confusion_primary"] = M.confusion(y, prim.to_numpy())
    T["calibration_primary_home"] = M.calibration_table((y == "H").astype(float), prim["p_H"].to_numpy(), 5)
    if out_dir is not None:
        reliability_figure(y, prim.to_numpy(), None, Path(out_dir) / "final_test_reliability_raw.png",
                           title=f"{oc['primary']} raw probabilities on {FINAL_TEST_SEASON} (no calibration applied)")
    T["vs_market"] = P.evaluate_vs_market(oof, feats, odds)
    # POST HOC supplement (defined after the test was seen; NOT part of the pre-declared H3 verdict)
    T["vs_market_all_matches"] = P.evaluate_vs_market(oof, feats, odds_alt) if odds_alt is not None else pd.DataFrame()

    crow, cboot = [], []
    cdf = preds["counts"]
    for target, chosen in selection["counts"].items():
        yh, ya = B.y_cols(target)
        ref = selection["count_reference"]
        sub = {n: cdf[(cdf.target == target) & (cdf.model == n)] for n in {chosen, ref}}
        for side in ("home", "away", "total"):
            ysd = {"home": feats[yh], "away": feats[ya], "total": feats[yh] + feats[ya]}[side]
            per = {}
            for n, g in sub.items():
                yy = ysd.loc[g.index].to_numpy()
                mu, al = g[f"mu_{side}"].to_numpy(), g[f"alpha_{side}"].to_numpy()
                ok = ~np.isnan(mu)
                kind = g["dist"].iloc[0]
                crow.append({"target": target, "side": side, "model": n, "role": "chosen" if n == chosen else "reference",
                             **M.count_metrics_dist(yy[ok], mu[ok], al[ok], kind)})
                per[n] = (g.index[ok], -M.count_logpmf(yy[ok], mu[ok], al[ok], kind), np.abs(yy[ok] - mu[ok]))
            if chosen != ref:
                common = per[chosen][0].intersection(per[ref][0])
                pos = lambda n: per[n][0].get_indexer(common)
                cboot.append({"target": target, "side": side, "model": chosen, "vs": ref,
                              **{f"logscore_{k}": v for k, v in M.paired_bootstrap(per[chosen][1][pos(chosen)],
                                                                                   per[ref][1][pos(ref)]).items()},
                              **{f"mae_{k}": v for k, v in M.paired_bootstrap(per[chosen][2][pos(chosen)],
                                                                              per[ref][2][pos(ref)]).items() if k != "n"}})
    T["counts"] = pd.DataFrame(crow)
    T["counts_bootstrap"] = pd.DataFrame(cboot)

    mk = preds["markets"]
    gm = selection["goal_markets"]
    lines = [c for c in mk.columns if c.startswith("over_")]
    mrows = []
    for market in lines + ["btts"]:
        loss = {}
        for name, g in mk.groupby("model"):
            f = feats.loc[g.index]
            tot = f["y_home_goals"] + f["y_away_goals"]
            truth = (f["y_home_goals"] > 0) & (f["y_away_goals"] > 0) if market == "btts" else tot > float(market.split("_")[1])
            loss[name] = M.per_match_binary_log_loss(truth.astype(float).to_numpy(), g[market].to_numpy())
        b = M.paired_bootstrap(loss[gm["model"]], loss[gm["reference"]])
        mrows.append({"market": market, "model_log_loss": float(loss[gm["model"]].mean()),
                      "base_rate_log_loss": float(loss[gm["reference"]].mean()), **b})
    T["goal_markets"] = pd.DataFrame(mrows)
    T["verdicts"] = verdicts(T, selection)
    return T


def verdicts(T, selection) -> pd.DataFrame:
    oc, rows = selection["outcome"], []

    def add(h, status, detail):
        rows.append({"hypothesis": h, "result": status, "detail": detail})

    b = T["outcome_bootstrap"]
    r = b[(b.model == oc["primary"]) & (b.vs == oc["reference"])]
    if len(r):
        r = r.iloc[0]
        add("H1 primary beats league-frequency baseline", "SUPPORTED" if r.ci_high < 0 else "NOT SUPPORTED",
            f"log-loss diff {r.mean_diff:+.4f} (95% CI {r.ci_low:+.4f}..{r.ci_high:+.4f})")
    for _, r in b[b.vs == oc["primary"]].iterrows():
        res = "better than primary" if r.ci_high < 0 else "worse than primary" if r.ci_low > 0 else "no difference detected"
        add(f"H2 {r.model} vs {oc['primary']}", res.upper(), f"diff {r.mean_diff:+.4f} (CI {r.ci_low:+.4f}..{r.ci_high:+.4f})")
    vm = T["vs_market"]
    if len(vm):
        r = vm[vm.model == oc["primary"]]
        if len(r):
            r = r.iloc[0]
            res = ("MARKET BETTER (as expected)" if r.ci_low > 0 else
                   "MODEL BETTER THAN MARKET - scrutinise before believing" if r.ci_high < 0 else "NO DIFFERENCE DETECTED")
            add("H3 primary vs bookmaker closing odds", res,
                f"model {r.model_log_loss:.4f} vs market {r.market_log_loss:.4f}; diff {r.mean_diff:+.4f} "
                f"(CI {r.ci_low:+.4f}..{r.ci_high:+.4f}); overround {r.avg_overround:.3f}")
    else:
        add("H3 primary vs bookmaker closing odds", "NOT EVALUATED", "no usable odds for 2025/26")
    for _, r in T["counts_bootstrap"].iterrows():
        better = r.logscore_ci_high < 0
        expected = r.target in ("shots", "shots_on_target", "corners", "goals") and r.side in ("home", "away")
        unexpected = (expected and not better) or (not expected and better)
        add(f"H4 {r.target}/{r.side}: {r.model} vs {r.vs}",
            ("BEATS CONSTANT" if better else "NO GAIN DETECTED") + (" (unexpected)" if unexpected else ""),
            f"log-score loss diff {r.logscore_mean_diff:+.4f} (CI {r.logscore_ci_low:+.4f}..{r.logscore_ci_high:+.4f}); "
            f"MAE diff {r.mae_mean_diff:+.4f}")
    for _, r in T["goal_markets"].iterrows():
        res = "BEATS BASE RATE" if r.ci_high < 0 else "WORSE THAN BASE RATE" if r.ci_low > 0 else "NO GAIN DETECTED"
        add(f"H5 {r.market}", res, f"diff {r.mean_diff:+.4f} (CI {r.ci_low:+.4f}..{r.ci_high:+.4f})")
    return pd.DataFrame(rows)
