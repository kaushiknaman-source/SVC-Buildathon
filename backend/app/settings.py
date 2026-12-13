from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


API_KEY = os.getenv("INCREMENTAL_API_KEY", "")
DB_PATH = ROOT / os.getenv("INCREMENTAL_DB_PATH", "data/incremental.db")
CORS_ORIGIN = os.getenv("INCREMENTAL_CORS_ORIGIN", "http://localhost:5173")
UPLOAD_DIR = ROOT / "data" / "uploads"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

# Public read-only demo: uploads and approvals are switched off and old plans are pruned.
DEMO_MODE = _flag("INCREMENTAL_DEMO_MODE")
MAX_PLANS_KEPT = int(os.getenv("INCREMENTAL_MAX_PLANS_KEPT", "200"))

# Built React app (npm run build). When present, the API also serves the web app on the same port.
STATIC_DIR = ROOT / os.getenv("INCREMENTAL_STATIC_DIR", "frontend/dist")
