"""Unified provider interface. A provider returns one RawSeasonFile per season;
ingestion never needs to know where the bytes came from."""
from __future__ import annotations

import hashlib
import io
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import settings


class ProviderError(RuntimeError):
    pass


@dataclass
class RawSeasonFile:
    season: str
    df: pd.DataFrame            # all columns as strings, exactly as the source gave them
    source: str                 # provider identifier stored on every row
    location: str               # URL or local path
    sha256: str
    n_bytes: int
    collected_at_utc: str
    local_path: str | None = None


def _frame_from_bytes(content: bytes) -> pd.DataFrame:
    # utf-8-sig: football-data files start with a BOM.
    return pd.read_csv(io.BytesIO(content), encoding="utf-8-sig", dtype=str)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MatchDataProvider(ABC):
    name: str

    @abstractmethod
    def fetch_season(self, season: str) -> RawSeasonFile: ...


class FootballDataCoUkProvider(MatchDataProvider):
    """https://www.football-data.co.uk/netherlands.php  (free CSVs, no key).
    No explicit licence text was found on the site: see README 'Licensing'."""
    name = "football-data.co.uk"

    def __init__(self, raw_dir: Path = settings.DATA_RAW, delay_s: float = 1.5, timeout_s: int = 30):
        self.raw_dir = Path(raw_dir) / "football_data_co_uk"
        self.delay_s, self.timeout_s = delay_s, timeout_s

    def url(self, season: str) -> str:
        return settings.FOOTBALL_DATA_URL.format(code=settings.season_code(season),
                                                 div=settings.DIVISION_CODE)

    def fetch_season(self, season: str) -> RawSeasonFile:
        import requests  # local import: offline/CSV-upload use needs no requests
        url = self.url(season)
        try:
            resp = requests.get(url, timeout=self.timeout_s,
                                headers={"User-Agent": "eredivisie-research/0.1"})
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ProviderError(f"Download failed for {season} ({url}): {exc}") from exc
        time.sleep(self.delay_s)  # be polite to a free hobbyist server
        content = resp.content
        collected = _now()
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        path = self.raw_dir / f"{settings.DIVISION_CODE}_{settings.season_code(season)}_{collected.replace(':', '')}.csv"
        path.write_bytes(content)  # immutable raw snapshot, timestamped
        return RawSeasonFile(season, _frame_from_bytes(content), self.name, url,
                             hashlib.sha256(content).hexdigest(), len(content), collected, str(path))


class CsvFileProvider(MatchDataProvider):
    """Manual upload / local file in football-data.co.uk column layout."""
    name = "manual-csv"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def fetch_season(self, season: str) -> RawSeasonFile:
        if not self.path.exists():
            raise ProviderError(f"File not found: {self.path}")
        content = self.path.read_bytes()
        return RawSeasonFile(season, _frame_from_bytes(content), self.name, str(self.path),
                             hashlib.sha256(content).hexdigest(), len(content), _now(), str(self.path))
