"""Local disk cache with TTL and provenance metadata."""
from __future__ import annotations
import json
import os
import time
import hashlib
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    errors: int = 0

    def as_dict(self) -> dict:
        return {"hits": self.hits, "misses": self.misses,
                "writes": self.writes, "errors": self.errors}


class Cache:
    """Disk cache for DataFrames and JSON blobs with TTL and provenance."""

    def __init__(self, root: str | Path, ttl_hours: float = 6.0):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_hours * 3600
        self.stats = CacheStats()

    def _key(self, namespace: str, key: str) -> Path:
        h = hashlib.sha1(key.encode()).hexdigest()[:16]
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in key)[:40]
        return self.root / namespace / f"{safe}_{h}"

    def _meta_path(self, base: Path) -> Path:
        return base.with_suffix(".meta.json")

    def _fresh(self, meta_path: Path) -> bool:
        if not meta_path.exists():
            return False
        try:
            meta = json.loads(meta_path.read_text())
            age = time.time() - meta.get("written_at", 0)
            return age < self.ttl_seconds
        except Exception:
            return False

    def get_df(self, namespace: str, key: str) -> Optional[pd.DataFrame]:
        base = self._key(namespace, key)
        csv_path = base.with_suffix(".csv")
        if csv_path.exists() and self._fresh(self._meta_path(base)):
            try:
                df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
                self.stats.hits += 1
                return df
            except Exception as e:
                log.warning("cache read error %s: %s", csv_path, e)
                self.stats.errors += 1
        self.stats.misses += 1
        return None

    def set_df(self, namespace: str, key: str, df: pd.DataFrame, source: str = "yfinance") -> None:
        base = self._key(namespace, key)
        base.parent.mkdir(parents=True, exist_ok=True)
        try:
            df.to_csv(base.with_suffix(".csv"))
            self._meta_path(base).write_text(json.dumps({
                "key": key,
                "source": source,
                "rows": int(len(df)),
                "written_at": time.time(),
                "written_at_iso": datetime.now(timezone.utc).isoformat(),
            }))
            self.stats.writes += 1
        except Exception as e:
            log.warning("cache write error %s: %s", base, e)
            self.stats.errors += 1

    def get_json(self, namespace: str, key: str) -> Optional[Any]:
        base = self._key(namespace, key)
        path = base.with_suffix(".json")
        if path.exists() and self._fresh(self._meta_path(base)):
            try:
                self.stats.hits += 1
                return json.loads(path.read_text())
            except Exception:
                self.stats.errors += 1
        self.stats.misses += 1
        return None

    def set_json(self, namespace: str, key: str, obj: Any, source: str = "yfinance") -> None:
        base = self._key(namespace, key)
        base.parent.mkdir(parents=True, exist_ok=True)
        try:
            base.with_suffix(".json").write_text(json.dumps(obj, default=str))
            self._meta_path(base).write_text(json.dumps({
                "key": key, "source": source, "written_at": time.time(),
                "written_at_iso": datetime.now(timezone.utc).isoformat(),
            }))
            self.stats.writes += 1
        except Exception as e:
            log.warning("cache json write error %s: %s", base, e)
            self.stats.errors += 1
