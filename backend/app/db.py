"""SQLite persistence for plans, recommendations, approvals, uploads and the audit log.
Customer feature rows stay in Parquet files; the DB only holds app state."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, UniqueConstraint, create_engine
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


class Lead(Base):
    """Pipeline state of one customer (lead). Model scores are computed live; only what a person changes is stored."""
    __tablename__ = "leads"
    __table_args__ = (UniqueConstraint("dataset", "customer_ref"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset: Mapped[str] = mapped_column(String(50))
    customer_ref: Mapped[str] = mapped_column(String(20), index=True)
    status: Mapped[str] = mapped_column(String(20), default="new", index=True)
    owner: Mapped[str | None] = mapped_column(String(100), nullable=True)
    last_action: Mapped[int | None] = mapped_column(Integer, nullable=True)  # e-mail last sent (arm index)
    contacted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    next_follow_up: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    follow_ups_sent: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    events = relationship("LeadEvent", back_populates="lead", cascade="all, delete-orphan", order_by="LeadEvent.id")


class LeadEvent(Base):
    __tablename__ = "lead_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    lead_id: Mapped[int] = mapped_column(ForeignKey("leads.id"), index=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    kind: Mapped[str] = mapped_column(String(30))  # status, note, contacted, follow_up_scheduled, follow_up_sent
    text: Mapped[str] = mapped_column(String(1000))
    lead = relationship("Lead", back_populates="events")


class ContentDraft(Base):
    """Generated marketing text (e-mail, social post, follow-up, campaign brief)."""
    __tablename__ = "content_drafts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(30), index=True)
    title: Mapped[str] = mapped_column(String(200))
    inputs: Mapped[dict] = mapped_column(JSON)
    output: Mapped[dict] = mapped_column(JSON)
    generator: Mapped[str] = mapped_column(String(100))  # "template" or "llm:<model>"
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Campaign(Base):
    """A generated campaign: a targeting plan (ML) plus its brief and message drafts."""
    __tablename__ = "campaigns"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    plan_id: Mapped[int] = mapped_column(ForeignKey("plans.id"))
    goal: Mapped[str] = mapped_column(String(200))
    brief: Mapped[dict] = mapped_column(JSON)
    generator: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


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
