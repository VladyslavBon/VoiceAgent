"""Data retention: delete what we no longer need, keep what the business needs.

- call transcripts (call_turns) and per-turn events: deleted after N days; the call row
  keeps its aggregates (status, duration, cost, Decision API outcome).
- callback requests: contact details cleared after M days (the request itself stays).
- appointments are business records and are not touched.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from voiceagent.db.models import Call, CallbackRequest, CallEvent, CallTurn


async def apply_retention(
    db: AsyncSession, *, transcript_days: int, contact_days: int, now: datetime | None = None
) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    old_calls = select(Call.id).where(Call.created_at < now - timedelta(days=transcript_days))
    turns = await db.execute(delete(CallTurn).where(CallTurn.call_id.in_(old_calls)))
    events = await db.execute(delete(CallEvent).where(CallEvent.call_id.in_(old_calls)))
    contacts = await db.execute(
        update(CallbackRequest)
        .where(
            CallbackRequest.created_at < now - timedelta(days=contact_days),
            CallbackRequest.customer_phone.is_not(None),
        )
        .values(customer_phone=None, customer_name=None)
    )
    await db.commit()
    return {
        "deleted_turns": turns.rowcount,  # type: ignore[attr-defined]
        "deleted_events": events.rowcount,  # type: ignore[attr-defined]
        "cleared_callback_contacts": contacts.rowcount,  # type: ignore[attr-defined]
    }
