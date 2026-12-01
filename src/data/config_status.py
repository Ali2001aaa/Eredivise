"""Which API credentials are configured (names only; values are never read into the UI)."""
from __future__ import annotations

import os

API_KEYS = {"API_FOOTBALL_KEY": "API-Football (live-данные, составы, события)",
            "FOOTBALL_DATA_ORG_TOKEN": "football-data.org (расписание, запасной источник)"}


def key_status(env=None, secrets=None) -> list[dict]:
    env = os.environ if env is None else env
    secrets = secrets or {}
    rows = []
    for name, provider in API_KEYS.items():
        where = "переменная окружения" if env.get(name) else "Streamlit secrets" if secrets.get(name) else ""
        rows.append({"name": name, "provider": provider, "configured": bool(where), "where": where})
    return rows
