"""Booking + retrieval against real Postgres/Redis (+ Gemini embeddings, OpenRouter
reranker). Run: pytest -m integration"""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError

from voiceagent.core.config import get_settings
from voiceagent.core.redis import create_redis
from voiceagent.db.models import Appointment, Tenant
from voiceagent.db.session import create_engine, create_session_factory
from voiceagent.domain.booking import BookingError, book, free_slots
from voiceagent.domain.scenario import ScenarioSpec

pytestmark = pytest.mark.integration

SPEC = ScenarioSpec.model_validate_json(
    (Path(__file__).parent.parent / "data/demo/scenario.json").read_text("utf-8")
)


def next_weekday(wd: int) -> date:
    d = date.today() + timedelta(days=1)
    while d.weekday() != wd:
        d += timedelta(days=1)
    return d


@pytest.fixture
async def env() -> AsyncIterator[tuple]:
    settings = get_settings()
    engine = create_engine(settings)
    factory = create_session_factory(engine)
    redis = create_redis(settings)
    async with factory() as s:
        tenant = Tenant(name="t", slug=f"t-{uuid.uuid4().hex[:8]}", settings={})
        s.add(tenant)
        await s.commit()
        tid = tenant.id
    yield factory, redis, tid
    async with factory() as s:
        await s.delete(await s.get(Tenant, tid))
        await s.commit()
    await redis.aclose()
    await engine.dispose()


def at(day: date, hhmm: str) -> datetime:
    return datetime.combine(day, datetime.strptime(hhmm, "%H:%M").time(), SPEC.tz)


async def test_slots_respect_hours_and_existing_bookings(env: tuple) -> None:
    factory, redis, tid = env
    monday = next_weekday(0)
    now = datetime.now(SPEC.tz)
    haircut = SPEC.service("womens_haircut")
    assert haircut
    async with factory() as db:
        slots = await free_slots(db, SPEC, tid, monday, haircut, now)
        assert slots[0] == at(monday, "10:00") and slots[-1] == at(monday, "18:00")

        await book(
            db,
            redis,
            SPEC,
            tenant_id=tid,
            call_id=None,
            service=haircut,
            starts_at=at(monday, "10:00"),
            customer_name="A",
            customer_phone="1",
            now=now,
        )
        slots = await free_slots(db, SPEC, tid, monday, haircut, now)
    # 10:00-11:00 is taken, so 10:00 and 10:30 (would overlap) are gone, 11:00 is free.
    assert at(monday, "10:00") not in slots and at(monday, "10:30") not in slots
    assert at(monday, "11:00") in slots
    async with factory() as db:
        assert await free_slots(db, SPEC, tid, next_weekday(6), haircut, now) == []  # Sunday


async def test_overlap_rejected_by_app_and_by_database(env: tuple) -> None:
    factory, redis, tid = env
    tue = next_weekday(1)
    now = datetime.now(SPEC.tz)
    coloring, mens = SPEC.service("coloring"), SPEC.service("mens_haircut")
    assert coloring and mens
    async with factory() as db:
        await book(
            db,
            redis,
            SPEC,
            tenant_id=tid,
            call_id=None,
            service=coloring,
            starts_at=at(tue, "12:00"),
            customer_name="A",
            customer_phone="1",
            now=now,
        )
        with pytest.raises(BookingError, match="taken"):
            await book(
                db,
                redis,
                SPEC,
                tenant_id=tid,
                call_id=None,
                service=mens,
                starts_at=at(tue, "13:00"),
                customer_name="B",
                customer_phone="2",
                now=now,
            )
    # Bypass the app entirely: the exclusion constraint still refuses the overlap.
    async with factory() as db:
        db.add(
            Appointment(
                tenant_id=tid,
                service_key="x",
                starts_at=at(tue, "13:30"),
                ends_at=at(tue, "14:00"),
                customer_name="C",
                customer_phone="3",
            )
        )
        with pytest.raises(IntegrityError):
            await db.commit()


async def test_retry_in_same_call_is_idempotent(env: tuple) -> None:
    factory, redis, tid = env
    wed = next_weekday(2)
    now = datetime.now(SPEC.tz)
    call_id = None  # appointments.call_id is a FK; idempotency keyed on call needs a call row
    mani = SPEC.service("manicure")
    assert mani
    async with factory() as db:
        from voiceagent.db.models import Call
        from voiceagent.domain.enums import CallDirection

        call = Call(tenant_id=tid, direction=CallDirection.INBOUND, outcome={})
        db.add(call)
        await db.commit()
        call_id = call.id
        first = await book(
            db,
            redis,
            SPEC,
            tenant_id=tid,
            call_id=call_id,
            service=mani,
            starts_at=at(wed, "15:00"),
            customer_name="A",
            customer_phone="1",
            now=now,
        )
        again = await book(
            db,
            redis,
            SPEC,
            tenant_id=tid,
            call_id=call_id,
            service=mani,
            starts_at=at(wed, "15:00"),
            customer_name="A",
            customer_phone="1",
            now=now,
        )
    assert again.already_existed and again.appointment_id == first.appointment_id


async def test_concurrent_overlapping_bookings_only_one_wins(env: tuple) -> None:
    factory, redis, tid = env
    thu = next_weekday(3)
    now = datetime.now(SPEC.tz)
    haircut = SPEC.service("womens_haircut")
    assert haircut

    async def attempt(start: str, who: str) -> str:
        async with factory() as db:
            try:
                await book(
                    db,
                    redis,
                    SPEC,
                    tenant_id=tid,
                    call_id=None,
                    service=haircut,
                    starts_at=at(thu, start),
                    customer_name=who,
                    customer_phone="0",
                    now=now,
                )
                return "ok"
            except BookingError:
                return "rejected"

    results = await asyncio.gather(
        *(attempt(t, w) for t, w in [("16:00", "A"), ("16:30", "B"), ("16:00", "C")])
    )
    assert sorted(results) == ["ok", "rejected", "rejected"]


async def test_retrieval_finds_policies_and_rejects_off_topic() -> None:
    from voiceagent.db.repo import get_or_create_tenant
    from voiceagent.rag.embeddings import build_embedder
    from voiceagent.rag.rerank import build_reranker
    from voiceagent.rag.store import search

    settings = get_settings()
    engine = create_engine(settings)
    emb, rr = build_embedder(settings), build_reranker(settings)
    try:
        async with create_session_factory(engine)() as db:
            t = await get_or_create_tenant(db, settings.demo_tenant_slug, "x")
            on_topic = []
            for q, heading in [
                ("do you take Visa?", "Payment"),
                ("what happens if I'm late?", "Booking and arriving"),
                ("is there parking nearby?", "Finding us"),
                ("how much is a deep conditioning mask?", "Add-ons"),  # PDF table
            ]:
                hits = await search(db, emb, tenant_id=t.id, query=q, reranker=rr)
                assert hits and hits[0].text.startswith(heading), (q, hits)
                on_topic.append(hits[0].score)
            # No score threshold separates "no answer" cleanly (README, stage 10), so the
            # check is relative: off-domain questions score below every real answer.
            for q in ["who won the football match?", "what's the weather tomorrow?"]:
                hits = await search(db, emb, tenant_id=t.id, query=q, reranker=rr)
                assert all(h.score < min(on_topic) for h in hits), (q, hits)
    finally:
        await emb.aclose()
        if rr:
            await rr.aclose()
        await engine.dispose()


def test_spec_roundtrips_as_json() -> None:
    assert ScenarioSpec.model_validate(json.loads(SPEC.model_dump_json())) == SPEC
