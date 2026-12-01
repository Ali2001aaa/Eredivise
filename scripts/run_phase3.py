"""Phase 3: walk-forward comparison of advanced models, calibration, feature importance, market benchmark.

  python -m scripts.run_phase3                         # eval seasons 2023/24 + 2024/25 (walk-forward)
  python -m scripts.run_phase3 --eval 2022/23 2023/24 2024/25 --no-counts

Seasons 2025/26 (final test) and 2026/27 are locked and NOT touched. No model is selected automatically."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import settings
from src.data import database as db
from src.data.odds import load_odds
from src.data.validation import load_wide
from src.evaluation import phase3 as P
from src.evaluation.importance import permutation_importance_logloss
from src.evaluation.walk_forward import eligible_pool, walk_forward
from src.features.pre_match import build_features, feature_columns
from src.models import baselines as B
from src.models import counts_advanced as C
from src.models.calibration import reliability_figure


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(settings.DB_PATH))
    ap.add_argument("--eval", nargs="*", default=["2023/24", "2024/25"])
    ap.add_argument("--step-days", type=int, default=28)
    ap.add_argument("--count-step-days", type=int, default=56)
    ap.add_argument("--min-train", type=int, default=200, help="minimum training matches before predicting a block")
    ap.add_argument("--no-counts", action="store_true")
    ap.add_argument("--no-catboost", action="store_true")
    ap.add_argument("--catboost-counts", action="store_true", help="also fit CatBoost count models (slow)")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    dbp = Path(a.db)
    if not dbp.exists():
        print(f"Database not found: {dbp}. Run scripts.run_phase1 first."); return 2
    conn = db.connect(a.db)
    out = dbp.parent / "reports"; out.mkdir(parents=True, exist_ok=True)

    wide = load_wide(conn)
    if wide.empty:
        print("Database has no matches. Run scripts.run_phase1 first."); return 2
    have = sorted(set(wide.season))
    warm = [s for s in settings.WARMUP_SEASONS if s in have]
    print(f"Seasons in DB: {have}\nWarm-up seasons present (features/Elo only): {warm or 'NONE - features start cold'}")
    feats = build_features(wide)
    cols = feature_columns(feats)
    wide_cols = C.advanced_feature_columns(cols)
    use_cb = C.HAS_CATBOOST and not a.no_catboost
    print(f"CatBoost: {'enabled' if use_cb else 'not installed or disabled (pip install catboost to enable)'}")

    # ---------------- outcome
    print("\n##### 1X2 walk-forward (out-of-sample, expanding window, refit every %d days) #####" % a.step_days)
    oof = walk_forward(feats, a.eval, P.outcome_fit_predicts(wide_cols, use_cb), a.step_days, a.min_train)
    P.add_blend(oof, ["logreg", "dixon_coles", "hgb"] + (["catboost"] if use_cb else []))
    summ = P.summarize_outcome(oof, feats)
    summ.to_csv(out / "p3_outcome_summary.csv", index=False)
    print(summ[summ.season == "ALL"].sort_values("log_loss").drop(columns="season").to_string(index=False))
    print("\nBy season (log_loss):")
    print(summ.pivot(index="model", columns="season", values="log_loss").to_string())
    boot = P.bootstrap_vs_references(oof, feats)
    boot.to_csv(out / "p3_outcome_bootstrap.csv", index=False)
    print("\nPaired bootstrap of log-loss difference (negative = row model better; CI excluding 0 = supported):")
    print(boot.to_string(index=False))
    allp = pd.concat({k: v for k, v in oof.items() if len(v)}, names=["model", "idx"]).reset_index()
    allp["match_id"] = feats.loc[allp["idx"], "match_id"].to_numpy()
    allp.drop(columns="idx").to_csv(out / "p3_oof_outcome.csv", index=False)

    # ---------------- goal markets
    print("\n##### Over/Under & BTTS walk-forward #####")
    mk = walk_forward(feats, a.eval, P.market_fit_predicts(), a.step_days, a.min_train)
    msum = P.summarize_markets(mk, feats)
    msum.to_csv(out / "p3_goal_markets.csv", index=False)
    print(msum.pivot(index="market", columns="model", values="log_loss").to_string())

    # ---------------- counts
    if not a.no_counts:
        print("\n##### Count models walk-forward (log_score higher = better; coverage_80 target ~0.80) #####")
        specs = P.count_specs(wide_cols, use_cb and a.catboost_counts)
        cnt = P.evaluate_counts_walk_forward(feats, a.eval, specs, list(B.COUNT_TARGETS), a.count_step_days,
                                            min_train=a.min_train)
        cnt.to_csv(out / "p3_counts.csv", index=False)
        for side in ("home", "away", "total"):
            print(f"\n-- {side} --")
            print(cnt[cnt.side == side].drop(columns="side").to_string(index=False))

    # ---------------- calibration of the best non-trivial model
    cands = summ[(summ.season == "ALL") & (summ.model != "league_frequency")].sort_values("log_loss")
    best = cands.iloc[0]["model"]
    print(f"\n##### Calibration (best walk-forward log loss: {best}) #####")
    if len(a.eval) >= 2:
        p = oof[best]; p = p[p[P.PROB_COLS].notna().all(axis=1)]
        f = feats.loc[p.index]
        cal, cals = P.calibration_experiment(p[P.PROB_COLS], f["y_result"], f["season"], a.eval[-2], a.eval[-1])
        cal.to_csv(out / "p3_calibration.csv", index=False)
        print(cal.to_string(index=False))
        bm = cal[cal.method != "none"].sort_values("log_loss").iloc[0]["method"]
        te = (f["season"] == a.eval[-1]).to_numpy()
        reliability_figure(f.loc[te, "y_result"].to_numpy(), cals["none"], cals[bm], out / "p3_reliability.png",
                           title=f"{best}: raw vs {bm} calibrated ({a.eval[-1]}, calibrator fit on {a.eval[-2]})")
        print(f"Reliability diagram: {out / 'p3_reliability.png'}")
    else:
        print("Need >= 2 evaluation seasons (fit on first, test on last).")

    # ---------------- permutation importance (train < last eval season, test on last)
    pool = eligible_pool(feats)
    tr, va = pool[pool.season < a.eval[-1]], pool[pool.season == a.eval[-1]]
    print(f"\n##### Permutation importance on {a.eval[-1]} (n={len(va)}; log-loss increase when shuffled) #####")
    for label, model, fcols in (("logreg", B.LogRegOutcome().fit(tr), B.OUTCOME_FEATURES),
                                ("hgb", C.GBOutcome("hgb", C.hgb_classifier_factory(), wide_cols).fit(tr), wide_cols)):
        imp = permutation_importance_logloss(model.predict_proba, va[fcols], va["y_result"].to_numpy(), fcols)
        imp.to_csv(out / f"p3_importance_{label}.csv", index=False)
        print(f"\n{label} (baseline log loss {imp.attrs['baseline_log_loss']:.4f}) top 15:")
        print(imp.head(15).to_string(index=False))

    # ---------------- market benchmark
    print("\n##### Model vs bookmaker closing/market probabilities (benchmark only) #####")
    odds, used = load_odds(settings.DATA_RAW, a.eval)
    print("Odds columns used per season:", used)
    ev = P.evaluate_vs_market(oof, feats, odds)
    if ev.empty:
        print("No usable odds matched (raw files missing or no odds columns).")
    else:
        ev.to_csv(out / "p3_vs_market.csv", index=False)
        print(ev.sort_values("model_log_loss").to_string(index=False))
        print("A model whose log loss is not clearly below the market's has no demonstrated edge.")
    print(f"\nReports in {out}. 2025/26 and 2026/27 untouched. No model has been selected for the final test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
