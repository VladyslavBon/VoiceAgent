"""Tenant content: scenario (structured facts), knowledge base, bookings, callbacks."""

import json
import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from voiceagent.api.security import require_admin
from voiceagent.db.models import Appointment, CallbackRequest, KBChunk, KBDocument, Tenant
from voiceagent.db.repo import latest_scenario, upsert_scenario
from voiceagent.domain.scenario import ScenarioSpec
from voiceagent.rag.screening import make_screen
from voiceagent.rag.store import ingest_document, search

router = APIRouter(
    prefix="/tenants/{slug}", tags=["tenants"], dependencies=[Depends(require_admin)]
)
SCENARIO_KEY = "reception"


async def _tenant(s: AsyncSession, slug: str) -> Tenant:
    tenant = (await s.execute(select(Tenant).where(Tenant.slug == slug))).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(404, f"tenant {slug!r} not found")
    return tenant


class ScenarioOut(BaseModel):
    version: int
    spec: ScenarioSpec


@router.get("/scenario", response_model=ScenarioOut)
async def get_scenario(slug: str, request: Request) -> ScenarioOut:
    async with request.app.state.session_factory() as s:
        tenant = await _tenant(s, slug)
        sc = await latest_scenario(s, tenant.id, SCENARIO_KEY)
    if sc is None:
        raise HTTPException(404, "no scenario")
    return ScenarioOut(version=sc.version, spec=ScenarioSpec.model_validate(sc.spec))


@router.put("/scenario", response_model=ScenarioOut)
async def put_scenario(slug: str, spec: ScenarioSpec, request: Request) -> ScenarioOut:
    """Validated by ScenarioSpec; a changed spec becomes a new immutable version.
    New calls pick it up; calls in progress keep the version they started with."""
    async with request.app.state.session_factory() as s:
        tenant = await _tenant(s, slug)
        sc = await upsert_scenario(
            s, tenant, key=SCENARIO_KEY, spec=json.loads(spec.model_dump_json())
        )
        await s.commit()
    return ScenarioOut(version=sc.version, spec=spec)


class KBDocIn(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    markdown: str = Field(min_length=1, max_length=200_000)


@router.post("/kb", status_code=201)
async def put_kb_document(slug: str, doc: KBDocIn, request: Request) -> dict[str, Any]:
    async with request.app.state.session_factory() as s:
        tenant = await _tenant(s, slug)
        stored = await ingest_document(
            s,
            request.app.state.embedder,
            tenant_id=tenant.id,
            title=doc.title,
            markdown=doc.markdown,
            source="api",
            screen=make_screen(request.app.state.decision_model),
        )
        await s.commit()
    return {"id": stored.id, "title": stored.title, "content_hash": stored.content_hash}


@router.get("/kb")
async def list_kb(slug: str, request: Request) -> list[dict[str, Any]]:
    """Documents with chunk counts; quarantined chunks (instructions aimed at the AI,
    found at ingest) are listed so a human can review them."""
    async with request.app.state.session_factory() as s:
        tenant = await _tenant(s, slug)
        docs = (
            await s.execute(
                select(KBDocument)
                .where(KBDocument.tenant_id == tenant.id)
                .order_by(KBDocument.title)
            )
        ).scalars()
        out = []
        for d in docs:
            chunks = (
                await s.execute(select(KBChunk).where(KBChunk.document_id == d.id))
            ).scalars().all()  # fmt: skip
            out.append({
                "title": d.title, "source": d.source, "updated_at": d.updated_at,
                "chunks": len(chunks),
                "quarantined": [c.text[:200] for c in chunks if c.meta.get("quarantined")],
            })  # fmt: skip
        return out


@router.get("/kb/search")
async def kb_search(slug: str, q: str, request: Request) -> dict[str, Any]:
    """Debug view of what the agent's search_knowledge tool would get."""
    async with request.app.state.session_factory() as s:
        tenant = await _tenant(s, slug)
        hits = await search(
            s, request.app.state.embedder, tenant_id=tenant.id, query=q,
            reranker=request.app.state.reranker,
        )  # fmt: skip
    return {"found": bool(hits), "hits": [h.__dict__ for h in hits]}


class AppointmentOut(BaseModel):
    id: uuid.UUID
    call_id: uuid.UUID | None
    service_key: str
    starts_at: datetime
    customer_name: str
    customer_phone: str
    status: str


@router.get("/appointments", response_model=list[AppointmentOut])
async def list_appointments(slug: str, request: Request) -> list[Appointment]:
    async with request.app.state.session_factory() as s:
        tenant = await _tenant(s, slug)
        rows = await s.execute(
            select(Appointment)
            .where(Appointment.tenant_id == tenant.id)
            .order_by(Appointment.starts_at)
        )
        return list(rows.scalars())


@router.get("/callbacks")
async def list_callbacks(slug: str, request: Request) -> list[dict[str, Any]]:
    async with request.app.state.session_factory() as s:
        tenant = await _tenant(s, slug)
        rows = await s.execute(
            select(CallbackRequest)
            .where(CallbackRequest.tenant_id == tenant.id)
            .order_by(CallbackRequest.created_at.desc())
        )
        return [
            {
                "id": c.id,
                "call_id": c.call_id,
                "reason": c.reason,
                "customer_name": c.customer_name,
                "customer_phone": c.customer_phone,
                "created_at": c.created_at,
            }
            for c in rows.scalars()
        ]
