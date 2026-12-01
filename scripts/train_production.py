"""Train a production candidate from the frozen selection and promote it only if the gates allow.

  python -m scripts.train_production            # normal: gates decide
  python -m scripts.train_production --force    # promote even if there is too little new data / challenger is worse
                                                # (the baseline sanity gate can never be forced)
Requires the one-shot final test to have been run (models/final_test.lock)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import settings
from src.data import database as db
from src.data.validation import load_wide
from src.features.pre_match import build_features
from src.models.production import FinalTestNotRun, retrain
from src.models.registry import ModelRegistry


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(settings.DB_PATH))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if not Path(a.db).exists():
        print(f"Database not found: {a.db}"); return 2
    conn = db.connect(a.db)
    wide = load_wide(conn)
    if wide.empty:
        print("Database has no matches."); return 2
    sel = json.loads((settings.ROOT / "config" / "final_selection.json").read_text(encoding="utf-8"))
    reg = ModelRegistry(settings.ARTIFACTS_DIR)
    try:
        d = retrain(build_features(wide), sel, reg, force=a.force)
    except FinalTestNotRun as exc:
        print(exc); return 2
    print(json.dumps(d, indent=2, default=str))
    print(f"Current production version: {reg.current_version()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
