
import uuid
from datetime import date, datetime, time, timezone
from sqlalchemy import Date, DateTime, Integer, JSON, String, Time
from sqlalchemy import (
    Date,
    DateTime,
    Integer,
    JSON,
    String,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    filename: Mapped[str] = mapped_column(
        String(255), nullable=False
    )

    file_type: Mapped[str] = mapped_column(
        String(20), nullable=False
    )

    file_size: Mapped[int] = mapped_column(
        Integer, nullable=False
    )

    total_chunks: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )

    chunking_strategy: Mapped[str] = mapped_column(
        String(50), nullable=False
    )

    status: Mapped[str] = mapped_column(
        String(30), nullable=False, default="processed"
    )

    metadata_json: Mapped[dict] = mapped_column(
        "metadata", JSON, nullable=False, default=dict
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class Booking(Base):
    __tablename__ = "bookings"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    session_id: Mapped[str] = mapped_column(
        String(255), nullable=False, index=True
    )

    name: Mapped[str] = mapped_column(
        String(150), nullable=False
    )

    email: Mapped[str] = mapped_column(
        String(255), nullable=False, index=True
    )

    interview_date: Mapped[date] = mapped_column(
        Date, nullable=False
    )

    interview_time: Mapped[time] = mapped_column(
        Time, nullable=False
    )

    status: Mapped[str] = mapped_column(
        String(30), nullable=False, default="pending"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
