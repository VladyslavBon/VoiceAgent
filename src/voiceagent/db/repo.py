"""Small data-access helpers shared by the API and the agent worker."""

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from voiceagent.db.models import Call, Scenario, Tenant
from voiceagent.domain.enums import CallDirection


async def get_or_create_tenant(session: AsyncSession, slug: str, name: str) -> Tenant:
    # INSERT ... ON CONFLICT DO NOTHING: safe when API and worker race on first start.
    await session.execute(
        insert(Tenant)
        .values(slug=slug, name=name, settings={})
        .on_conflict_do_nothing(index_elements=[Tenant.slug])
    )
    return (await session.execute(select(Tenant).where(Tenant.slug == slug))).scalar_one()


async def create_call(
    session: AsyncSession,
    tenant: Tenant,
    *,
    direction: CallDirection = CallDirection.INBOUND,
    room_name: str | None = None,
) -> Call:
    call = Call(tenant_id=tenant.id, direction=direction, room_name=room_name, outcome={})
    session.add(call)
    await session.flush()
    return call


async def upsert_scenario(
    session: AsyncSession,
    tenant: Tenant,
    *,
    key: str,
    spec: dict[str, object],
    direction: CallDirection = CallDirection.INBOUND,
) -> Scenario:
    """Scenario versions are immutable: a changed spec becomes version N+1, an identical
    spec returns the current version (calls keep pointing at the version they used)."""
    current = (
        await session.execute(
            select(Scenario)
            .where(Scenario.tenant_id == tenant.id, Scenario.key == key)
            .order_by(Scenario.version.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if current and current.spec == spec:
        return current
    scenario = Scenario(
        tenant_id=tenant.id,
        key=key,
        version=(current.version + 1) if current else 1,
        direction=direction,
        spec=spec,
    )
    session.add(scenario)
    await session.flush()
    return scenario


async def latest_scenario(session: AsyncSession, tenant_id: object, key: str) -> Scenario | None:
    return (
        await session.execute(
            select(Scenario)
            .where(Scenario.tenant_id == tenant_id, Scenario.key == key)
            .order_by(Scenario.version.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
