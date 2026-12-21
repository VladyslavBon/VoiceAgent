"""Per-tenant daily spend limit (FinOps, stage 11).

Spend is what calls.cost_usd already records (list prices of LLM/STT/TTS usage). The check
runs at call admission, before a room exists: an over-budget tenant costs nothing more.
A call already in progress is never cut off by it; a hard cap on a single call is
MAX_CALL_DURATION_S plus the LLM's output token cap.
"""

import uuid
from datetime import datetime, time
from decimal import Decimal
from zoneinfo import ZoneInfo

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from voiceagent.db.models import Call, Tenant


async def spent_today(session: AsyncSession, tenant_id: uuid.UUID, tz: str) -> Decimal:
    """Sum of call costs since local midnight in the tenant's time zone."""
    zone = ZoneInfo(tz)
    midnight = datetime.combine(datetime.now(zone).date(), time(0), tzinfo=zone)
    total = await session.scalar(
        select(func.coalesce(func.sum(Call.cost_usd), 0)).where(
            Call.tenant_id == tenant_id, Call.created_at >= midnight
        )
    )
    return Decimal(total or 0)


def daily_budget(tenant: Tenant, default_usd: float) -> Decimal | None:
    """tenants.settings["daily_budget_usd"] overrides the default; 0 or less = no limit."""
    value = Decimal(str(tenant.settings.get("daily_budget_usd", default_usd)))
    return value if value > 0 else None
