"""After a call: Decision API + `call.completed` webhook. Used by the worker when a
call ends and by the API on demand (recompute)."""

import uuid
from typing import Any

from livekit.agents import llm
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from voiceagent.db.models import Call, Tenant
from voiceagent.decisions.call_outcome import DecisionResult, decide_call
from voiceagent.integrations.webhooks import Delivery, deliver
from voiceagent.observability import tracing


async def process_call(
    factory: async_sessionmaker[AsyncSession],
    call_id: uuid.UUID,
    models: list[llm.LLM],
    *,
    send_webhook: bool = True,
) -> tuple[DecisionResult, Delivery | None]:
    with tracing.tracer().start_as_current_span("call_decision") as span:
        span.set_attribute("call.id", str(call_id))
        async with factory() as db:
            result = await decide_call(db, call_id, models)
        span.set_attribute("decision.outcome", result.decision.outcome)
        span.set_attribute("decision.conflicts", len(result.conflicts))
    async with factory() as db:
        call = await db.get(Call, call_id)
        tenant = await db.get(Tenant, call.tenant_id) if call else None
        hook: dict[str, Any] = (tenant.settings or {}).get("webhook", {}) if tenant else {}
        payload = {
            "call_id": str(call_id),
            "status": call.status.value if call else None,
            "end_reason": call.end_reason if call else None,
            **result.model_dump(mode="json"),
        }
    delivery = None
    if send_webhook and hook.get("url") and hook.get("secret"):
        delivery = await deliver(hook["url"], hook["secret"], "call.completed", payload)
    return result, delivery
