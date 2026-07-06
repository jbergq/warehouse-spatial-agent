"""Tiny disk-backed memoize for JSON results and file artifacts.

Imports only wsa.config. No eviction, no TTL. ~30 lines of logic.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from wsa import config

_CACHE = Path(config.CACHE_DIR)


def _ensure_dir() -> Path:
    _CACHE.mkdir(parents=True, exist_ok=True)
    return _CACHE


def key(*parts) -> str:
    """Compute a stable sha256 hex key from any number of repr-able parts."""
    h = hashlib.sha256()
    for p in parts:
        h.update(repr(p).encode())
    return h.hexdigest()


def get(k: str) -> dict | None:
    """Return cached dict for key k, or None if not present."""
    path = _ensure_dir() / f"{k}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def put(k: str, value: dict) -> None:
    """Store value (must be JSON-serialisable) under key k."""
    path = _ensure_dir() / f"{k}.json"
    path.write_text(json.dumps(value))


def cached_path(k: str, suffix: str) -> Path:
    """Return a deterministic Path for a file artifact (e.g. a crop image).

    The file is NOT written here; caller checks existence and writes if missing.
    """
    _ensure_dir()
    return _CACHE / f"{k}{suffix}"
