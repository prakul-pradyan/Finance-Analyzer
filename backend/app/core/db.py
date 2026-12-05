"""
SQLAlchemy models and session management.

All user data hangs off a User row. Every query in the API is scoped to the
current user (see api/deps.py), so one account cannot read another's data.
"""
from datetime import datetime, timezone
from typing import Iterator

from sqlalchemy import (
    Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text,
    create_engine, event,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from app.core.config import get_settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False, default="user")  # user | admin
    created_at = Column(DateTime, default=utcnow)

    uploads = relationship("Upload", back_populates="user", cascade="all, delete-orphan")
    refresh_tokens = relationship("RefreshToken", back_populates="user", cascade="all, delete-orphan")


class RefreshToken(Base):
    __tablename__ = "refresh_tokens"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    token_hash = Column(String(64), unique=True, nullable=False)
    expires_at = Column(DateTime, nullable=False)
    revoked = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=utcnow)

    user = relationship("User", back_populates="refresh_tokens")


class Upload(Base):
    __tablename__ = "uploads"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    num_rows = Column(Integer, default=0)
    status = Column(String(20), default="processing")  # processing | completed | failed
    error = Column(Text, nullable=True)
    mlflow_run_id = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=utcnow)

    user = relationship("User", back_populates="uploads")
    transactions = relationship("Transaction", back_populates="upload", cascade="all, delete-orphan")
    results = relationship("Result", back_populates="upload", cascade="all, delete-orphan")


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True)
    upload_id = Column(Integer, ForeignKey("uploads.id"), nullable=False, index=True)
    date = Column(DateTime, nullable=True)
    amount = Column(Float, nullable=False)
    description = Column(String(500), nullable=True)
    category = Column(String(100), nullable=True)          # label from the CSV, if any
    predicted_category = Column(String(100), nullable=True)  # final category after hybrid routing
    category_source = Column(String(20), nullable=True)    # csv | classifier | llm | local_rules
    category_confidence = Column(Float, nullable=True)
    is_anomaly = Column(Boolean, default=False)
    anomaly_score = Column(Float, nullable=True)
    anomaly_explanation = Column(Text, nullable=True)      # JSON: top feature contributions
    cluster_label = Column(Integer, nullable=True)

    upload = relationship("Upload", back_populates="transactions")


class Result(Base):
    __tablename__ = "results"

    id = Column(Integer, primary_key=True)
    upload_id = Column(Integer, ForeignKey("uploads.id"), nullable=False, index=True)
    kind = Column(String(50), nullable=False)  # summary | prediction | anomaly | segmentation | categorization | errors
    payload = Column(Text, nullable=False)     # JSON
    created_at = Column(DateTime, default=utcnow)

    upload = relationship("Upload", back_populates="results")


class LLMCall(Base):
    """Every LLM call is logged: provider, tokens, cost estimate and latency."""
    __tablename__ = "llm_calls"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    purpose = Column(String(50), nullable=False)  # categorize | chat | insight
    provider = Column(String(20), nullable=False)
    model = Column(String(100), nullable=False)
    prompt_version = Column(String(20), nullable=False)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    latency_ms = Column(Integer, default=0)
    cost_usd = Column(Float, default=0.0)
    created_at = Column(DateTime, default=utcnow)


class CategoryCache(Base):
    """Cache of LLM / rule categorizations keyed by a hash of the redacted, normalized description."""
    __tablename__ = "category_cache"

    key = Column(String(64), primary_key=True)
    category = Column(String(100), nullable=True)
    confidence = Column(Float, default=0.0)
    provider = Column(String(20), nullable=False)
    created_at = Column(DateTime, default=utcnow)


class Budget(Base):
    """A monthly spending limit for one category, per user."""
    __tablename__ = "budgets"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    category = Column(String(64), nullable=False)
    monthly_limit = Column(Float, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class TwoFactor(Base):
    """TOTP secret for a user. Enabled only after the user proves the authenticator works."""
    __tablename__ = "two_factor"

    user_id = Column(Integer, ForeignKey("users.id"), primary_key=True)
    secret = Column(String(64), nullable=False)
    enabled = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class PasswordReset(Base):
    """One-time password reset token. Only its hash is stored."""
    __tablename__ = "password_resets"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    token_hash = Column(String(64), unique=True, nullable=False)
    expires_at = Column(DateTime, nullable=False)
    used = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class AuditLog(Base):
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    action = Column(String(50), nullable=False)
    target = Column(String(100), nullable=True)
    ip = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=utcnow)


def _make_engine():
    url = get_settings().database_url
    kwargs = {}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    eng = create_engine(url, **kwargs)
    if url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _sqlite_fk(dbapi_conn, _):
            dbapi_conn.execute("PRAGMA foreign_keys=ON")
    return eng


engine = _make_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
