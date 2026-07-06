"""wsa.web: FastAPI backend serving the warehouse-spatial-agent UI."""
from __future__ import annotations

from wsa.web.server import app, main

__all__ = ["app", "main"]
