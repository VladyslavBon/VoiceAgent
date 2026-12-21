import json
import uuid
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from livekit import api as lk
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from voiceagent.agent.providers import LLM_PROVIDERS
from voiceagent.agent.turn_profiles import PROFILES
from voiceagent.api.security import require_admin
from voiceagent.core.config import Settings
from voiceagent.db.models import Call, CallTurn, Tenant
from voiceagent.db.repo import create_call, get_or_create_tenant
from voiceagent.domain.budget import daily_budget, spent_today
from voiceagent.domain.concurrency import acquire_slot, within_rate_limit
from voiceagent.domain.enums import CallDirection, CallEventType, CallStatus, Speaker

router = APIRouter(tags=["calls"])


class WebCallOut(BaseModel):
    call_id: uuid.UUID
    room: str
    livekit_url: str
    token: str


class TurnOut(BaseModel):
    seq: int
    speaker: Speaker
    text: str
    interrupted: bool
    started_at: datetime
    response_latency_ms: int | None


class EventOut(BaseModel):
    ts: datetime
    type: CallEventType
    payload: dict[str, Any]


class CallOut(BaseModel):
    id: uuid.UUID
    status: CallStatus
    direction: CallDirection
    room_name: str | None
    started_at: datetime | None
    ended_at: datetime | None
    end_reason: str | None
    cost_usd: Decimal | None
    outcome: dict[str, Any]  # Decision API result (see POST /calls/{id}/decision)
    turns: list[TurnOut]
    events: list[EventOut]


def mint_web_token(
    settings: Settings,
    *,
    room: str,
    call_id: uuid.UUID,
    profile: str | None = None,
    llm: str | None = None,
) -> str:
    """Token for a browser participant. Its RoomConfiguration dispatches our agent into
    the room on join, carrying call_id as job metadata (explicit dispatch)."""
    return (
        lk.AccessToken(settings.livekit_api_key, settings.livekit_api_secret.get_secret_value())
        .with_identity(f"web-{uuid.uuid4().hex[:8]}")
        .with_name("Web caller")
        .with_ttl(timedelta(minutes=15))
        .with_grants(lk.VideoGrants(room_join=True, room=room))
        .with_room_config(
            lk.RoomConfiguration(
                agents=[
                    lk.RoomAgentDispatch(
                        agent_name=settings.agent_name,
                        metadata=json.dumps(
                            {
                                k: v
                                for k, v in {
                                    "call_id": str(call_id),
                                    "profile": profile,
                                    "llm": llm,
                                }.items()
                                if v
                            }
                        ),
                    )
                ]
            )
        )
        .to_jwt()
    )


@router.post("/web-calls", response_model=WebCallOut, status_code=201)
async def create_web_call(
    request: Request, profile: str | None = None, llm: str | None = None
) -> WebCallOut:
    """Start a browser call with the demo tenant: creates the Call row and a join token.

    `profile` picks a turn-taking profile for A/B runs; `llm` overrides the LLM chain
    (e.g. `google`, `groq,google`)."""
    if profile is not None and profile not in PROFILES:
        raise HTTPException(422, f"unknown profile {profile!r}; known: {sorted(PROFILES)}")
    if llm is not None and not set(llm.split(",")) <= set(LLM_PROVIDERS):
        raise HTTPException(422, f"unknown llm chain {llm!r}; providers: {LLM_PROVIDERS}")
    st = request.app.state
    settings: Settings = st.settings
    # Public and every call spends LLM/STT money: cap calls per client IP. Behind a
    # proxy, run uvicorn with --proxy-headers so this is the caller, not the proxy.
    ip = request.client.host if request.client else "unknown"
    if not await within_rate_limit(
        st.redis, f"web-calls:{ip}", settings.web_calls_per_ip_per_hour, 3600
    ):
        raise HTTPException(429, "too many calls from this address", {"Retry-After": "3600"})
    async with st.session_factory() as s:
        tenant = await get_or_create_tenant(s, settings.demo_tenant_slug, "Demo salon")
        budget = daily_budget(tenant, settings.tenant_daily_budget_usd)
        if budget is not None and await spent_today(s, tenant.id, tenant.timezone) >= budget:
            raise HTTPException(
                429,
                f"tenant daily budget of {budget} USD is spent",
                headers={"Retry-After": "3600"},
            )
        call = await create_call(s, tenant, direction=CallDirection.INBOUND)
        call.room_name = f"call-{call.id}"
        # Short reservation: the worker extends it once the agent actually joins.
        if not await acquire_slot(
            st.redis,
            tenant.id,
            call.id,
            limit=settings.tenant_max_concurrent_calls,
            ttl_s=settings.slot_join_ttl_s,
        ):
            # Kept as a failed call: rejected attempts are part of capacity analytics.
            call.status = CallStatus.FAILED
            call.end_reason = "tenant_concurrency_limit"
            await s.commit()
            raise HTTPException(
                429,
                f"tenant has {settings.tenant_max_concurrent_calls} calls in progress",
                headers={"Retry-After": "30"},
            )
        await s.commit()
    return WebCallOut(
        call_id=call.id,
        room=call.room_name,
        livekit_url=settings.livekit_url.replace("http", "ws", 1),
        token=mint_web_token(
            settings, room=call.room_name, call_id=call.id, profile=profile, llm=llm
        ),
    )


class CallSummaryOut(BaseModel):
    id: uuid.UUID
    tenant: str
    status: CallStatus
    created_at: datetime
    started_at: datetime | None
    ended_at: datetime | None
    end_reason: str | None
    cost_usd: Decimal | None
    outcome: str | None  # Decision API outcome, if decided
    needs_human: bool | None
    turns: int


@router.get("/calls", response_model=list[CallSummaryOut], dependencies=[Depends(require_admin)])
async def list_calls(
    request: Request, tenant: str | None = None, limit: int = Query(50, ge=1, le=200)
) -> list[CallSummaryOut]:
    """Most recent calls first (the admin page's list)."""
    turns = (
        select(func.count()).where(CallTurn.call_id == Call.id).correlate(Call).scalar_subquery()
    )
    q = (
        select(Call, Tenant.slug, turns)
        .join(Tenant, Tenant.id == Call.tenant_id)
        .order_by(Call.created_at.desc())
        .limit(min(limit, 200))
    )
    if tenant:
        q = q.where(Tenant.slug == tenant)
    async with request.app.state.session_factory() as s:
        rows = (await s.execute(q)).all()
    out = []
    for call, slug, n in rows:
        decision = (call.outcome or {}).get("decision") or {}
        out.append(
            CallSummaryOut(
                id=call.id,
                tenant=slug,
                status=call.status,
                created_at=call.created_at,
                started_at=call.started_at,
                ended_at=call.ended_at,
                end_reason=call.end_reason,
                cost_usd=call.cost_usd,
                outcome=decision.get("outcome"),
                needs_human=decision.get("needs_human"),
                turns=n,
            )
        )
    return out


@router.get("/calls/{call_id}", response_model=CallOut, dependencies=[Depends(require_admin)])
async def get_call(call_id: uuid.UUID, request: Request) -> Call:
    async with request.app.state.session_factory() as s:
        call = (
            await s.execute(
                select(Call)
                .where(Call.id == call_id)
                .options(selectinload(Call.turns), selectinload(Call.events))
            )
        ).scalar_one_or_none()
    if call is None:
        raise HTTPException(404, "call not found")
    return call  # type: ignore[no-any-return]
