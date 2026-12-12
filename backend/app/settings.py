from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("INCREMENTAL_API_KEY", "")
DB_PATH = ROOT / os.getenv("INCREMENTAL_DB_PATH", "data/incremental.db")
CORS_ORIGIN = os.getenv("INCREMENTAL_CORS_ORIGIN", "http://localhost:5173")
UPLOAD_DIR = ROOT / "data" / "uploads"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
