"""Central configuration. No credentials live here (see .env.example)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
DATA_RAW = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "processed" / "eredivisie.db"
ALIASES_PATH = ROOT / "config" / "team_aliases.json"

COMPETITION = "Eredivisie"
DIVISION_CODE = "N1"

# 2021/22 .. 2025/26 = historical train/validate/test; 2026/27 = current only.
HISTORICAL_SEASONS = ["2021/22", "2022/23", "2023/24", "2024/25", "2025/26"]
CURRENT_SEASON = "2026/27"
ALL_SEASONS = HISTORICAL_SEASONS + [CURRENT_SEASON]

# Warm-up history: loaded ONLY so team form / Elo have a past. Never used for fitting or scoring models.
# (football-data.co.uk lists shots/corners/fouls/cards from 2017/18; 2019/20 was cut short by COVID.)
WARMUP_SEASONS = ["2017/18", "2018/19", "2019/20", "2020/21"]
INGEST_SEASONS = WARMUP_SEASONS + ALL_SEASONS

FOOTBALL_DATA_URL = "https://www.football-data.co.uk/mmz4281/{code}/{div}.csv"

# football-data.co.uk does not document the timezone of its Time column.
# UK time is ASSUMED (to be verified); only affects intra-day ordering.
SOURCE_TIMEZONE = "Europe/London"


def season_code(season: str) -> str:
    """'2024/25' -> '2425'."""
    start, end = season.split("/")
    return f"{start[2:]}{end[-2:]}"


def season_window(season: str):
    """Plausible date window (inclusive) for a season: Jul 1 .. Jun 30."""
    start = int(season.split("/")[0])
    return f"{start}-07-01", f"{start + 1}-06-30"
