"""SQLAlchemy ORM models for persistent CareFlow AI operational intelligence."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DepartmentModel(Base):
    __tablename__ = "departments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    default_opd_capacity: Mapped[int] = mapped_column(Integer, nullable=False)
    default_beds: Mapped[int] = mapped_column(Integer, nullable=False)
    default_staff: Mapped[int] = mapped_column(Integer, nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class RecommendationDecision(Base):
    """Persistent administrator decision audit trail for operational recommendations."""

    __tablename__ = "recommendations"

    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    department: Mapped[str] = mapped_column(String(100), nullable=False)
    target_date: Mapped[str] = mapped_column(String(20), nullable=False)
    title: Mapped[str] = mapped_column(String(220), nullable=False)
    action_type: Mapped[str] = mapped_column(String(80), nullable=False)
    trigger_rule: Mapped[str] = mapped_column(String(120), nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    severity: Mapped[str] = mapped_column(String(30), nullable=False)
    expected_demand_gap: Mapped[float | None] = mapped_column(Float, nullable=True)
    upper_bound_demand_gap: Mapped[float | None] = mapped_column(Float, nullable=True)
    safety_buffer: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    uncapped_additional_capacity: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    workforce_supported_additional_capacity: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )
    recommended_additional_capacity: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )
    insufficient_resource_info: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    requires_admin_review: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    status: Mapped[str] = mapped_column(String(20), default="PENDING", nullable=False)
    reviewer_note: Mapped[str] = mapped_column(Text, default="", nullable=False)
    reviewed_by: Mapped[str] = mapped_column(String(100), default="", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class AlertRecord(Base):
    """Persisted early warning alert & false-alarm verification state."""

    __tablename__ = "alerts"

    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    department: Mapped[str] = mapped_column(String(100), nullable=False)
    target_date: Mapped[str] = mapped_column(String(20), nullable=False)
    predicted_demand: Mapped[float] = mapped_column(Float, nullable=False)
    available_capacity: Mapped[int] = mapped_column(Integer, nullable=False)
    utilization_pct: Mapped[float] = mapped_column(Float, nullable=False)
    severity: Mapped[str] = mapped_column(String(30), nullable=False)
    is_false_alarm: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    actual_demand: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
