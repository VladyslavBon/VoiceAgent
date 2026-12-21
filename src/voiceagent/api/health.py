"""Dependency health checks, run concurrently with a per-check timeout."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Literal

from livekit import api as lk
from pydantic import BaseModel
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

Status = Literal["ok", "error"]


class CheckResult(BaseModel):
    status: Status
    latency_ms: float
    error: str | None = None


class HealthReport(BaseModel):
    status: Status
    checks: dict[str, CheckResult]


async def check_postgres(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))


async def check_redis(redis: Redis) -> None:
    await redis.ping()


async def check_livekit(client: lk.LiveKitAPI) -> None:
    await client.room.list_rooms(lk.ListRoomsRequest())


async def _timed(fn: Callable[[], Awaitable[None]], timeout_s: float) -> CheckResult:
    start = time.perf_counter()
    try:
        async with asyncio.timeout(timeout_s):
            await fn()
    except Exception as e:  # health checks must never raise
        msg = "timeout" if isinstance(e, TimeoutError) else f"{type(e).__name__}: {e}"
        return CheckResult(status="error", latency_ms=_ms_since(start), error=msg[:300])
    return CheckResult(status="ok", latency_ms=_ms_since(start))


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


async def run_checks(
    checks: dict[str, Callable[[], Awaitable[None]]], timeout_s: float
) -> HealthReport:
    results = await asyncio.gather(*(_timed(fn, timeout_s) for fn in checks.values()))
    by_name = dict(zip(checks, results, strict=True))
    overall: Status = "ok" if all(r.status == "ok" for r in results) else "error"
    return HealthReport(status=overall, checks=by_name)
