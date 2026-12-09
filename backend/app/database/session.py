"""Database configuration supporting PostgreSQL (production) and SQLite (local fallback)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

DEFAULT_SQLITE_PATH = Path(__file__).resolve().parents[3] / "careflow_local.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_SQLITE_PATH}")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for CareFlow AI."""


def init_db() -> None:
    """Create database tables if they do not exist, and backfill additive columns."""
    from app.models import orm  # noqa: F401

    Base.metadata.create_all(bind=engine)

    # Lightweight additive column check for existing local SQLite databases
    inspector = inspect(engine)
    if "recommendations" in inspector.get_table_names():
        existing_cols = {col["name"] for col in inspector.get_columns("recommendations")}
        additive_ddl = {
            "expected_demand_gap": "FLOAT",
            "upper_bound_demand_gap": "FLOAT",
            "safety_buffer": "FLOAT NOT NULL DEFAULT 0.0",
            "uncapped_additional_capacity": "INTEGER NOT NULL DEFAULT 0",
            "workforce_supported_additional_capacity": "INTEGER NOT NULL DEFAULT 0",
            "recommended_additional_capacity": "INTEGER NOT NULL DEFAULT 0",
            "insufficient_resource_info": "BOOLEAN NOT NULL DEFAULT 0",
            "requires_admin_review": "BOOLEAN NOT NULL DEFAULT 1",
        }
        with engine.begin() as conn:
            for col_name, ddl_type in additive_ddl.items():
                if col_name not in existing_cols:
                    conn.execute(
                        text(f"ALTER TABLE recommendations ADD COLUMN {col_name} {ddl_type}")
                    )


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
