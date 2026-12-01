"""Manual CSV upload, previews, and provider refresh. Nothing is written until commit_upload / refresh_from_provider."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError, ParserError

from config import settings
from src.data import database as db
from src.data.ingestion import ingest, parse_football_data
from src.data.providers import ProviderError, RawSeasonFile, _frame_from_bytes, _now

SEASON_RE = re.compile(r"^(\d{4})/(\d{2})$")


class UploadError(ValueError):
    pass


def check_season(season: str) -> str:
    m = SEASON_RE.match(season.strip())
    if not m or (int(m.group(1)) + 1) % 100 != int(m.group(2)):
        raise UploadError("Сезон нужно указать в формате 2025/26.")
    return season.strip()


def read_upload(content: bytes, season: str, filename: str = "upload.csv") -> RawSeasonFile:
    season = check_season(season)
    try:
        df = _frame_from_bytes(content)
    except (EmptyDataError, ParserError, UnicodeDecodeError) as exc:
        raise UploadError(f"Не удалось прочитать файл как CSV: {exc}") from exc
    if df.empty:
        raise UploadError("В файле нет строк с данными.")
    cols = {str(c).strip() for c in df.columns}
    missing = [c for c in ("Date", "HomeTeam", "AwayTeam") if c not in cols]
    if not ({"FTHG", "FTAG"} <= cols or {"HG", "AG"} <= cols):
        missing.append("FTHG/FTAG (счёт)")
    if missing:
        raise UploadError("В файле нет обязательных колонок: " + ", ".join(missing) + ". Ожидается формат football-data.co.uk.")
    return RawSeasonFile(season, df, "manual-csv", filename, hashlib.sha256(content).hexdigest(), len(content), _now())


def preview_upload(conn, raw: RawSeasonFile) -> dict:
    """What committing would do, computed without writing."""
    m, stats, issues = parse_football_data(raw)
    ex = pd.read_sql("SELECT match_id, home_goals, away_goals, match_status FROM matches WHERE season=?", conn, params=(raw.season,))
    ex = ex.set_index("match_id")
    new = changed = unchanged = 0
    for r in m.itertuples(index=False):
        if r.match_id not in ex.index:
            new += 1
            continue
        e = ex.loc[r.match_id]
        same = (r.match_status == e["match_status"]) and (
            (pd.isna(r.home_goals) and pd.isna(e["home_goals"])) or (r.home_goals == e["home_goals"] and r.away_goals == e["away_goals"]))
        unchanged += int(same)
        changed += int(not same)
    stat_cols = [c for c in ("HS", "AS", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR") if c in raw.df.columns]
    return {"rows_in_file": int(len(raw.df)), "matches_parsed": int(len(m)), "new": new, "changed": changed, "unchanged": unchanged,
            "excluded_or_duplicate": int(len(raw.df.dropna(how="all")) - len(m)), "stat_columns_present": stat_cols,
            "issues": pd.DataFrame(issues) if issues else pd.DataFrame(columns=["check", "severity", "detail"]),
            "existing_in_db": int(len(ex))}


def commit_upload(conn, raw: RawSeasonFile, content: bytes, save_dir=None, run_id: str | None = None) -> dict:
    run_id = run_id or db.utc_now_iso()
    save_dir = Path(save_dir or settings.DATA_RAW) / "manual_upload"
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / f"{settings.season_code(raw.season)}_{_now().replace(':', '')}.csv"
    path.write_bytes(content)                                   # immutable raw copy, like provider downloads
    raw.local_path = str(path)
    summary = ingest(conn, raw, run_id)
    issues = pd.read_sql("SELECT check_name, severity, detail FROM data_quality_log WHERE run_id=? AND stage='ingestion'", conn, params=(run_id,))
    return {"summary": summary, "issues": issues, "run_id": run_id, "saved_to": str(path)}


def refresh_from_provider(conn, provider, seasons, run_id: str | None = None) -> list[dict]:
    run_id = run_id or db.utc_now_iso()
    out = []
    for s in seasons:
        try:
            out.append({"season": s, "ok": True, "summary": ingest(conn, provider.fetch_season(s), run_id)})
        except (ProviderError, ValueError) as exc:
            db.log_issue(conn, run_id, "ingestion", "season_load_failed", "error", str(exc), season=s)
            conn.commit()
            out.append({"season": s, "ok": False, "error": str(exc)})
    return out
