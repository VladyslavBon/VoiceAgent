"""Booking logic, independent of LiveKit (unit/integration-testable on its own).

Double booking is prevented twice: a Redis lock serializes concurrent booking attempts
for the same business day (two calls racing for overlapping times), and an exclusion
constraint in Postgres (no overlapping tstzrange) is the hard guarantee if the lock ever
fails or expires.
"""

import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from voiceagent.db.models import Appointment
from voiceagent.domain.enums import AppointmentStatus
from voiceagent.domain.scenario import ScenarioSpec, Service


class BookingError(Exception):
    """A problem the caller can act on; the message is safe to say out loud."""


@dataclass(frozen=True)
class Booked:
    appointment_id: uuid.UUID
    service: Service
    starts_at: datetime
    already_existed: bool = False


def parse_day(value: str, today: date) -> date:
    try:
        day = date.fromisoformat(value.strip())
    except ValueError as e:
        raise BookingError(f"'{value}' is not a date in YYYY-MM-DD format") from e
    if day < today:
        raise BookingError("that date is in the past")
    if day > today + timedelta(days=60):
        raise BookingError("we only take bookings up to 60 days ahead")
    return day


def resolve_service(spec: ScenarioSpec, name: str) -> Service:
    service = spec.service(name)
    if service is None:
        known = ", ".join(s.name for s in spec.services)
        raise BookingError(f"we don't offer '{name}'. Services: {known}")
    return service


async def _busy_intervals(
    db: AsyncSession, tenant_id: uuid.UUID, start: datetime, end: datetime
) -> list[tuple[datetime, datetime]]:
    rows = await db.execute(
        select(Appointment.starts_at, Appointment.ends_at).where(
            Appointment.tenant_id == tenant_id,
            Appointment.status == AppointmentStatus.BOOKED,
            Appointment.starts_at < end,
            Appointment.ends_at > start,
        )
    )
    return [(s, e) for s, e in rows.all()]


async def free_slots(
    db: AsyncSession,
    spec: ScenarioSpec,
    tenant_id: uuid.UUID,
    day: date,
    service: Service,
    now: datetime,
) -> list[datetime]:
    candidates = [t for t in spec.candidate_slots(day, service) if t > now]
    if not candidates:
        return []
    dur = timedelta(minutes=service.duration_min)
    busy = await _busy_intervals(db, tenant_id, candidates[0], candidates[-1] + dur)
    return [t for t in candidates if all(t + dur <= s or t >= e for s, e in busy)]


async def book(
    db: AsyncSession,
    redis: Redis,
    spec: ScenarioSpec,
    *,
    tenant_id: uuid.UUID,
    call_id: uuid.UUID | None,
    service: Service,
    starts_at: datetime,
    customer_name: str,
    customer_phone: str,
    now: datetime,
) -> Booked:
    dur = timedelta(minutes=service.duration_min)
    if starts_at not in spec.candidate_slots(starts_at.date(), service) or starts_at <= now:
        raise BookingError("that time is outside our opening hours or not a valid start time")

    # Per day, not per slot: 10:00 (60 min) and 10:30 overlap but have different keys.
    lock = redis.lock(
        f"lock:booking:{tenant_id}:{starts_at.date().isoformat()}", timeout=10, blocking_timeout=5
    )
    if not await lock.acquire():
        raise BookingError("the booking system is busy, please try again in a moment")
    try:
        # Idempotent per call: a retried tool call returns the booking it already made.
        if call_id is not None:
            existing = (
                await db.execute(
                    select(Appointment).where(
                        Appointment.call_id == call_id,
                        Appointment.starts_at == starts_at,
                        Appointment.status == AppointmentStatus.BOOKED,
                    )
                )
            ).scalar_one_or_none()
            if existing:
                return Booked(existing.id, service, starts_at, already_existed=True)

        if await _busy_intervals(db, tenant_id, starts_at, starts_at + dur):
            raise BookingError("that time is already taken")
        appt = Appointment(
            tenant_id=tenant_id,
            call_id=call_id,
            service_key=service.key,
            starts_at=starts_at,
            ends_at=starts_at + dur,
            customer_name=customer_name,
            customer_phone=customer_phone,
        )
        db.add(appt)
        try:
            await db.commit()
        except IntegrityError as e:  # the DB-level guarantee
            await db.rollback()
            raise BookingError("that time was just taken") from e
        return Booked(appt.id, service, starts_at)
    finally:
        await lock.release()
