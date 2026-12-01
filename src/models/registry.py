"""File-based model registry. Versions are immutable directories; promotion only moves the CURRENT pointer,
so a worse model can never overwrite a good one."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib


class ModelNotFound(RuntimeError):
    pass


class ModelRegistry:
    def __init__(self, root):
        self.root = Path(root)

    # -- helpers
    def _dir(self, version):
        return self.root / version

    def new_version_id(self) -> str:
        base = "v" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        vid, i = base, 1
        while self._dir(vid).exists():
            i += 1
            vid = f"{base}-{i}"
        return vid

    # -- read
    def list_versions(self) -> list[dict]:
        if not self.root.exists():
            return []
        metas = []
        for d in sorted(p for p in self.root.iterdir() if p.is_dir() and (p / "metadata.json").exists()):
            metas.append(json.loads((d / "metadata.json").read_text(encoding="utf-8")))
        return sorted(metas, key=lambda m: m["trained_at_utc"])

    def current_version(self) -> str | None:
        f = self.root / "CURRENT"
        return f.read_text().strip() if f.exists() and f.read_text().strip() else None

    def load(self, version: str | None = None):
        version = version or self.current_version()
        if not version:
            raise ModelNotFound("No production model yet. Train one on the Model Performance page "
                                "(or: python -m scripts.train_production).")
        d = self._dir(version)
        if not (d / "bundle.joblib").exists():
            raise ModelNotFound(f"Model version {version} not found in {self.root}.")
        return joblib.load(d / "bundle.joblib"), json.loads((d / "metadata.json").read_text(encoding="utf-8"))

    def current_metadata(self) -> dict | None:
        v = self.current_version()
        if not v:
            return None
        f = self._dir(v) / "metadata.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    # -- write
    def save(self, bundle, meta: dict) -> str:
        vid = meta.get("version") or self.new_version_id()
        d = self._dir(vid)
        if d.exists():
            raise FileExistsError(f"Version {vid} already exists; versions are immutable.")
        d.mkdir(parents=True)
        meta = {**meta, "version": vid}
        joblib.dump(bundle, d / "bundle.joblib")
        (d / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return vid

    def promote(self, version: str, reason: str = "") -> None:
        if not (self._dir(version) / "bundle.joblib").exists():
            raise ModelNotFound(f"Cannot promote unknown version {version}.")
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "CURRENT").write_text(version)
        with open(self.root / "promotions.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                 "version": version, "reason": reason}) + "\n")
