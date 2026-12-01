"""Build the out-of-sample prediction history used by the Historical Analysis and Odds pages.

  python -m scripts.build_history

Uses the frozen selection in config/final_selection.json. 2025/26 predictions are read from the locked final test
(never recomputed); 2026/27 is computed walk-forward as live monitoring."""
from __future__ import annotations

import json
from pathlib import Path

from config import settings
from src.data import database as db
from src.data.validation import load_wide
from src.evaluation.history import build_history, save_history
from src.features.pre_match import build_features


def main(argv=None) -> int:
    dbp = Path(settings.DB_PATH)
    if not dbp.exists():
        print(f"Database not found: {dbp}"); return 2
    wide = load_wide(db.connect(dbp))
    if wide.empty:
        print("Database has no matches."); return 2
    sel = json.loads((settings.ROOT / "config" / "final_selection.json").read_text(encoding="utf-8"))
    reports = dbp.parent / "reports"
    hist, notes = build_history(build_features(wide), sel, reports)
    for n in notes:
        print("NOTE:", n)
    if hist["outcome"].empty:
        print("Nothing to save."); return 2
    paths = save_history(hist, reports)
    print({k: (len(v), paths[k]) for k, v in hist.items()})
    print(hist["outcome"].groupby("period")["match_id"].nunique().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
