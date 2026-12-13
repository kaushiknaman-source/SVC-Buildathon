"""Shared API helpers: errors, auth, demo-mode guards, audit log."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import Header, HTTPException
from sqlalchemy.orm import Session

from ml.config import SPECS

from . import settings
from .db import AuditLog
from .registry import ModelNotTrained, trained_outcomes


class ApiError(HTTPException):
    def __init__(self, status: int, code: str, message: str, details=None):
        super().__init__(status, detail={"code": code, "message": message, "details": details})


def require_key(x_api_key: str | None = Header(default=None)):
    """Write actions with consequences (approval, export, uploads) need the local API key.
    In the public demo there is no key: approvals are open and everything resets on restart."""
    if settings.DEMO_MODE:
        return
    if not settings.API_KEY:
        raise ApiError(503, "no_api_key_configured", "Set INCREMENTAL_API_KEY in .env to enable write endpoints")
    if x_api_key != settings.API_KEY:
        raise ApiError(401, "unauthorised", "Missing or invalid X-API-Key header")


def no_demo_uploads():
    if settings.DEMO_MODE:
        raise ApiError(403, "demo_mode", "Uploads are switched off in the public demo. Run the app locally to use your own customer list.")


def audit(s: Session, action: str, entity: str, detail: dict):
    s.add(AuditLog(action=action, entity=entity, detail=detail))


def spec_or_404(dataset: str):
    if dataset not in SPECS:
        raise ApiError(404, "unknown_dataset", f"Unknown dataset '{dataset}'")
    return SPECS[dataset]


def outcome_or_409(dataset: str, outcome: str | None) -> str:
    spec = spec_or_404(dataset)
    outcome = outcome or spec.primary_outcome
    if outcome not in trained_outcomes(dataset):
        raise ModelNotTrained(f"No trained model for {dataset}/{outcome}")
    return outcome


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(dt: datetime | None) -> datetime | None:
    """SQLite returns naive datetimes; everything is stored in UTC."""
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def iso(dt: datetime | None) -> str | None:
    dt = as_utc(dt)
    return dt.isoformat() if dt else None
