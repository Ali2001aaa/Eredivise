"""One-shot final historical test on season 2025/26.

  python -m scripts.run_final_test --confirm-final-test     # first and only time models are fit/predict
  python -m scripts.run_final_test                          # afterwards: re-prints the report from FROZEN predictions

Model choice comes from config/final_selection.json (frozen before this test). Predictions are saved and locked
(models/final_test.lock) BEFORE any metric is computed; they cannot be regenerated."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from config import settings
from src.data import database as db
from src.data.odds import load_odds
from src.data.validation import load_wide
from src.evaluation import final_test as FT
from src.features.pre_match import build_features

LOCK = settings.ROOT / "models" / "final_test.lock"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(settings.DB_PATH))
    ap.add_argument("--selection", default=str(settings.ROOT / "config" / "final_selection.json"))
    ap.add_argument("--confirm-final-test", action="store_true")
    ap.add_argument("--min-train", type=int, default=200)
    a = ap.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    if not Path(a.db).exists():
        print(f"Database not found: {a.db}"); return 2
    conn = db.connect(a.db)
    wide = load_wide(conn)
    fin = wide[(wide.season == FT.FINAL_TEST_SEASON) & (wide.match_status == "FINISHED")]
    if len(fin) == 0:
        print(f"No finished matches for {FT.FINAL_TEST_SEASON} in the database."); return 2
    selection = FT.load_selection(a.selection)
    out = Path(a.db).parent / "reports"; out.mkdir(parents=True, exist_ok=True)
    feats = build_features(wide)

    if LOCK.exists():
        print(f"Predictions already frozen ({json.loads(LOCK.read_text())['locked_at_utc']}). "
              "Reporting from the frozen files; nothing is refit.\n")
    else:
        if not a.confirm_final_test:
            print("This evaluates the held-out season ONCE. Models, features and hypotheses are frozen in\n"
                  f"{a.selection}. Re-run with --confirm-final-test to proceed. It cannot be repeated.")
            return 2
        print(f"Fitting walk-forward on {FT.FINAL_TEST_SEASON} ({len(fin)} finished matches)... no metrics are shown until "
              "predictions are saved and locked.")
        lock = FT.run_predictions(feats, selection, out, LOCK, min_train=a.min_train)
        print(f"Predictions frozen: {lock['n_matches_predicted']} matches, lock written to {LOCK}\n")

    preds = FT.load_predictions(feats, out, LOCK)
    odds, used = load_odds(settings.DATA_RAW, [FT.FINAL_TEST_SEASON], source="pinnacle_closing")   # as pre-declared (H3)
    odds_alt, used_alt = load_odds(settings.DATA_RAW, [FT.FINAL_TEST_SEASON], source="market_avg_closing")
    print("H3 odds (pre-declared, Pinnacle closing):", used)
    print("Post-hoc supplement odds (market-average closing):", used_alt)
    T = FT.report(feats, selection, preds, odds, out, odds_alt)
    print(f"\n=========== FINAL TEST {FT.FINAL_TEST_SEASON} ===========")
    print("\n--- 1X2 (raw probabilities, no calibration) ---"); print(T["outcome"].to_string(index=False))
    print("\nPaired bootstrap of log-loss difference (negative = row model better):")
    print(T["outcome_bootstrap"].to_string(index=False))
    print(f"\nConfusion matrix ({selection['outcome']['primary']}):"); print(T["confusion_primary"].to_string())
    print("\nCalibration of P(home win):"); print(T["calibration_primary_home"].to_string(index=False))
    print("\n--- Model vs bookmaker closing odds (benchmark) ---")
    print(T["vs_market"].to_string(index=False) if len(T["vs_market"]) else "no usable odds")
    print("\n--- POST HOC supplement: model vs market-AVERAGE closing odds, all matches that have them ---")
    print("(defined after seeing the test because Pinnacle closing covers only part of the season; average odds carry a larger")
    print(" margin, so this is a SOFTER benchmark than Pinnacle; it does not replace H3)")
    print(T["vs_market_all_matches"].to_string(index=False) if len(T["vs_market_all_matches"]) else "no usable odds")
    print("\n--- Count models: chosen vs league-mean constant ---"); print(T["counts"].to_string(index=False))
    print("\nPaired bootstrap (negative = chosen better):"); print(T["counts_bootstrap"].to_string(index=False))
    print("\n--- Goal markets: Dixon-Coles vs base rate ---"); print(T["goal_markets"].to_string(index=False))
    pd.set_option("display.max_colwidth", 120)
    print("\n=========== PRE-DECLARED HYPOTHESES ===========")
    print(T["verdicts"].to_string(index=False))
    for k, df in T.items():
        if isinstance(df, pd.DataFrame):
            df.to_csv(out / f"final_test_{k}.csv", index=False)
    (settings.ROOT / "models" / "final_test_result.json").write_text(json.dumps(
        {"season": FT.FINAL_TEST_SEASON, "verdicts": T["verdicts"].to_dict("records")}, indent=2, default=str))
    print(f"\nReports saved to {out} (final_test_*.csv, final_test_reliability_raw.png).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
