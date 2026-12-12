"""SQLite persistence for plans, recommendations, approvals, uploads and the audit log.
Customer feature rows stay in Parquet files; the DB only holds app state."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Float, ForeignKey, Integer, String, create_engine, DateTime
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .settings import DB_PATH


def utcnow():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Upload(Base):
    __tablename__ = "uploads"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset: Mapped[str] = mapped_column(String(50))
    filename: Mapped[str] = mapped_column(String(255))
    path: Mapped[str] = mapped_column(String(500))
    n_rows: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Plan(Base):
    __tablename__ = "plans"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset: Mapped[str] = mapped_column(String(50))
    outcome: Mapped[str] = mapped_column(String(50))
    source: Mapped[str] = mapped_column(String(50))  # "holdout" or "upload:<id>"
    model: Mapped[str] = mapped_column(String(50))
    budget_contacts: Mapped[int] = mapped_column(Integer)
    cost_per_contact: Mapped[float] = mapped_column(Float)
    value_per_response: Mapped[float] = mapped_column(Float)
    summary: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default="draft")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    recommendations = relationship("Recommendation", back_populates="plan", cascade="all, delete-orphan")
    approval = relationship("Approval", back_populates="plan", uselist=False, cascade="all, delete-orphan")


class Recommendation(Base):
    __tablename__ = "recommendations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    plan_id: Mapped[int] = mapped_column(ForeignKey("plans.id"), index=True)
    customer_ref: Mapped[str] = mapped_column(String(20), index=True)
    action: Mapped[int] = mapped_column(Integer)
    uplift: Mapped[float] = mapped_column(Float)
    uplift_lo: Mapped[float | None] = mapped_column(Float, nullable=True)
    uplift_hi: Mapped[float | None] = mapped_column(Float, nullable=True)
    expected_profit: Mapped[float] = mapped_column(Float)
    customer_group: Mapped[str] = mapped_column(String(20), index=True)
    rank: Mapped[int] = mapped_column(Integer, index=True)
    plan = relationship("Plan", back_populates="recommendations")


class Approval(Base):
    __tablename__ = "approvals"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    plan_id: Mapped[int] = mapped_column(ForeignKey("plans.id"), unique=True)
    approved_by: Mapped[str] = mapped_column(String(100))
    approved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    plan = relationship("Plan", back_populates="approval")


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    action: Mapped[str] = mapped_column(String(50))
    entity: Mapped[str] = mapped_column(String(50))
    detail: Mapped[dict] = mapped_column(JSON)


def make_engine(path=DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})


engine = make_engine()
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db(eng=None):
    Base.metadata.create_all(eng or engine)


def get_session():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()
