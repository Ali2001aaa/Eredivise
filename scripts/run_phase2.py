"""Phase 2: EDA -> leak-free features -> baseline evaluation on the VALIDATION season only.

  python -m scripts.run_phase2
Final-test season 2025/26 and current season 2026/27 are never used for fitting or scoring here.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import settings
from src.data import database as db
from src.data.validation import load_wide
from src.evaluation import backtesting as bt
from src.evaluation import eda
from src.evaluation import metrics as M
from src.features.pre_match import FEATURE_SCHEMA_VERSION, build_features, feature_columns


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(settings.DB_PATH))
    ap.add_argument("--train", nargs="*", default=["2021/22", "2022/23", "2023/24"])
    ap.add_argument("--valid", default="2024/25")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    out = Path(a.db).parent / "reports"; out.mkdir(parents=True, exist_ok=True)

    if not Path(a.db).exists():
        print(f"Database not found: {a.db}\nRun Phase 1 first (python -m scripts.run_phase1) or pass "
              "--db <path to your existing eredivisie.db>.")
        return 2
    conn = db.connect(a.db)
    has_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='matches'").fetchone()
    if not has_table or conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 0:
        conn.close()
        print(f"Database {a.db} has no matches (empty or wrong file).\nRun Phase 1 first "
              "(python -m scripts.run_phase1) or pass --db <path to the eredivisie.db that Phase 1 filled>.")
        return 2
    wide = load_wide(conn)
    print("=== EDA: season summary (finished matches) ===")
    s = eda.season_summary(wide); print(s.to_string(index=False)); s.to_csv(out / "eda_season_summary.csv", index=False)
    print("\n=== EDA: count dispersion (var/mean = 1 for Poisson) ===")
    d = eda.dispersion_table(wide); print(d.to_string(index=False)); d.to_csv(out / "eda_dispersion.csv", index=False)

    feats = build_features(wide)
    feats["feature_schema_version"] = FEATURE_SCHEMA_VERSION
    feats.to_sql("features_pre_match", conn, if_exists="replace", index=False)
    cols = feature_columns(feats)
    print(f"\nFeatures: {len(feats)} rows x {len(cols)} feature columns (schema {FEATURE_SCHEMA_VERSION}); "
          "stored in table features_pre_match")

    train, valid, excluded = bt.split_chronological(feats, a.train, a.valid)
    print(f"\nTrain {a.train}: {len(train)} matches | Validation {a.valid}: {len(valid)} matches")
    print("Excluded for < %d prior matches (burn-in), documented not hidden:" % bt.MIN_HISTORY)
    print(excluded.to_string())

    res, probas = bt.evaluate_outcome(train, valid)
    print("\n=== 1X2 baselines (validation) ===")
    print(res.to_string(index=False)); res.to_csv(out / "baseline_outcome.csv", index=False)
    best = res.sort_values("log_loss").iloc[0]["model"]
    ok = ~pd.isna(probas[best]).any(axis=1)
    print(f"\nConfusion matrix, best by log loss ({best}):")
    print(M.confusion(valid.loc[ok, "y_result"].to_numpy(), probas[best][ok]).to_string())
    print("\nCalibration of P(home win), %s:" % best)
    print(M.calibration_table((valid.loc[ok, "y_result"] == "H").to_numpy(), probas[best][ok, 0]).to_string(index=False))

    cnt = bt.evaluate_counts(train, valid)
    print("\n=== Count baselines (validation): MAE / RMSE / mean error / Poisson log score ===")
    print(cnt.to_string(index=False)); cnt.to_csv(out / "baseline_counts.csv", index=False)
    mk = bt.evaluate_goal_markets(train, valid)
    print("\n=== Over/Under & BTTS (validation) ===")
    print(mk.to_string(index=False)); mk.to_csv(out / "baseline_goal_markets.csv", index=False)
    print(f"\nReports written to {out}. Nothing from 2025/26 or 2026/27 was used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
