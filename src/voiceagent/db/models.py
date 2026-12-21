"""ORM models.

Tenant  ─┬─ Scenario (versioned script: goals, steps, required fields, facts)
         ├─ KBDocument ── KBChunk (text + embedding for RAG)
         └─ Call ─┬─ CallTurn  (what was said, by whom, latency per turn)
                  └─ CallEvent (interruptions, tool calls, metrics, fallbacks...)
"""

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any, ClassVar

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Column,
    Computed,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID, ExcludeConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from voiceagent.core import crypto
from voiceagent.domain.enums import (
    AppointmentStatus,
    CallDirection,
    CallEventType,
    CallStatus,
    Speaker,
)


class EncryptedText(TypeDecorator[str]):
    """A str column stored Fernet-encrypted (core/crypto.py). Transparent to the code:
    assign and read plain strings."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: str | None, dialect: Any) -> str | None:
        return None if value is None else crypto.encrypt(value)

    def process_result_value(self, value: str | None, dialect: Any) -> str | None:
        return None if value is None else crypto.decrypt(value)


EMBEDDING_DIM = 768  # text-embedding-3-small at 768 dimensions (MRL); change with a migration


def _enum(cls: type, name: str) -> Enum:
    # Store enum *values* ("in_progress"), not member names ("IN_PROGRESS").
    return Enum(cls, name=name, values_callable=lambda e: [m.value for m in e])


class Base(DeclarativeBase):
    type_annotation_map: ClassVar[dict[Any, Any]] = {dict[str, Any]: JSONB}


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)


class Tenant(TimestampMixin, Base):
    __tablename__ = "tenants"

    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(String(200))
    slug: Mapped[str] = mapped_column(String(100), unique=True)
    language: Mapped[str] = mapped_column(String(10), default="uk")
    timezone: Mapped[str] = mapped_column(String(64), default="Europe/Kyiv")
    settings: Mapped[dict[str, Any]] = mapped_column(default=dict)

    scenarios: Mapped[list["Scenario"]] = relationship(back_populates="tenant")


class Scenario(TimestampMixin, Base):
    """A conversation script. `spec` holds goals/steps/required fields/facts (validated
    by a Pydantic model in later stages). Versions are immutable; calls pin a version."""

    __tablename__ = "scenarios"
    __table_args__ = (UniqueConstraint("tenant_id", "key", "version"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id", ondelete="CASCADE"))
    key: Mapped[str] = mapped_column(String(100))  # e.g. "appointment_confirmation"
    version: Mapped[int] = mapped_column(Integer, default=1)
    direction: Mapped[CallDirection] = mapped_column(_enum(CallDirection, "call_direction"))
    spec: Mapped[dict[str, Any]] = mapped_column(default=dict)

    tenant: Mapped[Tenant] = relationship(back_populates="scenarios")


class KBDocument(TimestampMixin, Base):
    __tablename__ = "kb_documents"

    id: Mapped[uuid.UUID] = _uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(300))
    source: Mapped[str | None] = mapped_column(String(500))
    content_hash: Mapped[str] = mapped_column(String(64))

    chunks: Mapped[list["KBChunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class KBChunk(Base):
    __tablename__ = "kb_chunks"
    __table_args__ = (
        Index(
            "ix_kb_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_kb_chunks_tsv", "tsv", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("kb_documents.id", ondelete="CASCADE"), index=True
    )
    # Denormalized so retrieval filters by tenant without a join.
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))
    # Full-text side of hybrid retrieval; generated by Postgres, never written by us.
    tsv: Mapped[str] = mapped_column(
        TSVECTOR, Computed("to_tsvector('english', text)", persisted=True)
    )
    meta: Mapped[dict[str, Any]] = mapped_column(default=dict)

    document: Mapped[KBDocument] = relationship(back_populates="chunks")


class Call(TimestampMixin, Base):
    __tablename__ = "calls"

    id: Mapped[uuid.UUID] = _uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True
    )
    scenario_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("scenarios.id", ondelete="SET NULL")
    )
    direction: Mapped[CallDirection] = mapped_column(_enum(CallDirection, "call_direction"))
    status: Mapped[CallStatus] = mapped_column(
        _enum(CallStatus, "call_status"), default=CallStatus.QUEUED, index=True
    )
    room_name: Mapped[str | None] = mapped_column(String(200), unique=True)
    phone_number: Mapped[str | None] = mapped_column(EncryptedText)  # PII, encrypted
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    end_reason: Mapped[str | None] = mapped_column(String(100))
    outcome: Mapped[dict[str, Any]] = mapped_column(default=dict)  # Decision API output
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(10, 5))

    tenant: Mapped[Tenant] = relationship()
    turns: Mapped[list["CallTurn"]] = relationship(
        back_populates="call", cascade="all, delete-orphan", order_by="CallTurn.seq"
    )
    events: Mapped[list["CallEvent"]] = relationship(
        back_populates="call", cascade="all, delete-orphan", order_by="CallEvent.ts"
    )


class CallTurn(Base):
    __tablename__ = "call_turns"
    __table_args__ = (UniqueConstraint("call_id", "seq"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    call_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("calls.id", ondelete="CASCADE"))
    seq: Mapped[int] = mapped_column(Integer)
    speaker: Mapped[Speaker] = mapped_column(_enum(Speaker, "speaker"))
    text: Mapped[str] = mapped_column(Text)
    interrupted: Mapped[bool] = mapped_column(default=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # End-of-user-utterance → first agent audio, for agent turns.
    response_latency_ms: Mapped[int | None] = mapped_column(Integer)

    call: Mapped[Call] = relationship(back_populates="turns")


class CallEvent(Base):
    __tablename__ = "call_events"

    id: Mapped[uuid.UUID] = _uuid_pk()
    call_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("calls.id", ondelete="CASCADE"), index=True
    )
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    type: Mapped[CallEventType] = mapped_column(_enum(CallEventType, "call_event_type"))
    payload: Mapped[dict[str, Any]] = mapped_column(default=dict)

    call: Mapped[Call] = relationship(back_populates="events")


class Appointment(TimestampMixin, Base):
    """One booking. An exclusion constraint makes overlapping bookings impossible at the
    database level (not just identical start times: 10:00-11:00 vs 10:30-11:00 too),
    whatever happens in the app: concurrent calls, a retried tool, a bug."""

    __tablename__ = "appointments"
    __table_args__ = (
        ExcludeConstraint(
            (Column("tenant_id"), "="),
            (func.tstzrange(Column("starts_at"), Column("ends_at")), "&&"),
            name="ex_appointments_no_overlap",
            using="gist",
            where=text("status = 'booked'"),
        ),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True
    )
    call_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("calls.id", ondelete="SET NULL"))
    service_key: Mapped[str] = mapped_column(String(100))
    starts_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ends_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    customer_name: Mapped[str] = mapped_column(String(200))
    customer_phone: Mapped[str] = mapped_column(EncryptedText)  # PII, encrypted
    status: Mapped[AppointmentStatus] = mapped_column(
        _enum(AppointmentStatus, "appointment_status"), default=AppointmentStatus.BOOKED
    )


class CallbackRequest(Base):
    """Hand-off to a human: what the agent could not answer, for the front desk."""

    __tablename__ = "callback_requests"

    id: Mapped[uuid.UUID] = _uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"), index=True
    )
    call_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("calls.id", ondelete="SET NULL"))
    reason: Mapped[str] = mapped_column(Text)
    customer_name: Mapped[str | None] = mapped_column(String(200))
    customer_phone: Mapped[str | None] = mapped_column(EncryptedText)  # PII, encrypted
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
