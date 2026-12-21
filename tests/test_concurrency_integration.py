"""Per-tenant concurrent-call slots in real Redis. Run: pytest -m integration"""

import asyncio
import uuid

import pytest

from voiceagent.core.config import get_settings
from voiceagent.core.redis import create_redis
from voiceagent.domain.concurrency import (
    acquire_slot,
    active_calls,
    extend_slot,
    release_slot,
)

pytestmark = pytest.mark.integration


async def test_limit_is_atomic_under_concurrency() -> None:
    redis = create_redis(get_settings())
    tenant = uuid.uuid4()
    try:
        calls = [uuid.uuid4() for _ in range(10)]
        got = await asyncio.gather(
            *(acquire_slot(redis, tenant, c, limit=3, ttl_s=30) for c in calls)
        )
        assert sum(got) == 3 and await active_calls(redis, tenant) == 3
        winner = calls[got.index(True)]
        assert await acquire_slot(redis, tenant, winner, limit=3, ttl_s=30)  # re-entrant
        await release_slot(redis, tenant, winner)
        assert await acquire_slot(redis, tenant, uuid.uuid4(), limit=3, ttl_s=30)
    finally:
        await redis.delete(f"calls:active:{tenant}")
        await redis.aclose()


async def test_unclaimed_reservation_expires() -> None:
    redis = create_redis(get_settings())
    tenant = uuid.uuid4()
    try:
        never_joined, joined = uuid.uuid4(), uuid.uuid4()
        assert await acquire_slot(redis, tenant, never_joined, limit=2, ttl_s=0.5)
        assert await acquire_slot(redis, tenant, joined, limit=2, ttl_s=0.5)
        await extend_slot(redis, tenant, joined, 60)  # the agent joined this one
        await asyncio.sleep(0.7)
        assert await active_calls(redis, tenant) == 1  # the abandoned one freed itself
    finally:
        await redis.delete(f"calls:active:{tenant}")
        await redis.aclose()


def test_api_returns_429_over_tenant_limit() -> None:
    from fastapi.testclient import TestClient

    from voiceagent.api.app import create_app

    settings = get_settings()
    with TestClient(create_app()) as client:
        codes = [
            client.post("/web-calls").status_code
            for _ in range(settings.tenant_max_concurrent_calls + 1)
        ]
        assert codes[-1] == 429, codes
        r = client.post("/web-calls")
        assert r.headers.get("Retry-After") == "30"

    # Leave no reservations behind for the next tests / live calls.
    async def _cleanup() -> None:
        from sqlalchemy import select

        from voiceagent.db.models import Tenant
        from voiceagent.db.session import create_engine, create_session_factory

        engine = create_engine(settings)
        async with create_session_factory(engine)() as s:
            tid = (
                await s.execute(select(Tenant.id).where(Tenant.slug == settings.demo_tenant_slug))
            ).scalar_one()
        await engine.dispose()
        redis = create_redis(settings)
        await redis.delete(f"calls:active:{tid}")
        await redis.aclose()

    asyncio.run(_cleanup())


async def test_retention_deletes_old_transcripts_only() -> None:
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import func, select

    from voiceagent.db.models import Call, CallTurn, Tenant
    from voiceagent.db.session import create_engine, create_session_factory
    from voiceagent.domain.enums import CallDirection, Speaker
    from voiceagent.domain.retention import apply_retention

    engine = create_engine(get_settings())
    async with create_session_factory(engine)() as s:
        t = Tenant(name="r", slug=f"r-{uuid.uuid4().hex[:8]}", settings={})
        s.add(t)
        await s.flush()
        old = Call(tenant_id=t.id, direction=CallDirection.INBOUND, outcome={},
                   created_at=datetime.now(UTC) - timedelta(days=40))  # fmt: skip
        new = Call(tenant_id=t.id, direction=CallDirection.INBOUND, outcome={})
        s.add_all([old, new])
        await s.flush()
        for c in (old, new):
            s.add(CallTurn(call_id=c.id, seq=1, speaker=Speaker.USER, text="hi",
                           started_at=datetime.now(UTC)))  # fmt: skip
        await s.commit()
        await apply_retention(s, transcript_days=30, contact_days=90)
        left = dict(
            (await s.execute(
                select(CallTurn.call_id, func.count()).where(CallTurn.call_id.in_([old.id, new.id]))
                .group_by(CallTurn.call_id)
            )).all()
        )  # fmt: skip
        assert left == {new.id: 1}
        assert await s.get(Call, old.id) is not None  # the call itself (aggregates) stays
        await s.delete(await s.get(Tenant, t.id))
        await s.commit()
    await engine.dispose()


async def test_daily_budget_counts_only_today_and_tenant() -> None:
    from datetime import UTC, datetime, timedelta
    from decimal import Decimal

    from voiceagent.db.models import Call, Tenant
    from voiceagent.db.session import create_engine, create_session_factory
    from voiceagent.domain.budget import daily_budget, spent_today
    from voiceagent.domain.enums import CallDirection

    inbound = CallDirection.INBOUND

    engine = create_engine(get_settings())
    try:
        async with create_session_factory(engine)() as s:
            t = Tenant(name="budget", slug=f"budget-{uuid.uuid4().hex[:8]}")
            s.add(t)
            await s.flush()
            yesterday = datetime.now(UTC) - timedelta(days=2)
            s.add_all(
                [
                    Call(tenant_id=t.id, direction=inbound, room_name="a", cost_usd=Decimal("0.5")),
                    Call(
                        tenant_id=t.id, direction=inbound, room_name="b", cost_usd=Decimal("0.25")
                    ),
                    Call(
                        tenant_id=t.id,
                        direction=inbound,
                        room_name="c",
                        cost_usd=Decimal("9"),
                        created_at=yesterday,
                    ),  # two days ago: not today
                ]
            )
            await s.flush()
            assert await spent_today(s, t.id, "Europe/Kyiv") == Decimal("0.75")
            assert daily_budget(t, 2.0) == Decimal("2.0")
            t.settings = {"daily_budget_usd": 0}
            assert daily_budget(t, 2.0) is None  # unlimited
            await s.rollback()
    finally:
        await engine.dispose()


async def test_rate_limit_counts_per_key_and_window() -> None:
    from voiceagent.domain.concurrency import within_rate_limit

    redis = create_redis(get_settings())
    key = f"test:{uuid.uuid4().hex}"
    try:
        assert [await within_rate_limit(redis, key, 2, 60) for _ in range(3)] == [
            True,
            True,
            False,
        ]
        assert 0 < await redis.ttl(f"ratelimit:{key}") <= 60  # the window expires
        assert await within_rate_limit(redis, f"{key}-other", 2, 60)  # keys are separate
    finally:
        await redis.delete(f"ratelimit:{key}", f"ratelimit:{key}-other")
        await redis.aclose()
