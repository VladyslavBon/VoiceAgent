"""Load the demo salon: scenario spec + knowledge base (idempotent).

uv run python scripts/seed_demo.py
"""

import asyncio
import json
from pathlib import Path

from voiceagent.agent.providers import build_decision_model
from voiceagent.core.config import get_settings
from voiceagent.db.repo import get_or_create_tenant, upsert_scenario
from voiceagent.db.session import create_engine, create_session_factory
from voiceagent.domain.scenario import ScenarioSpec
from voiceagent.rag.embeddings import build_embedder
from voiceagent.rag.parsing import KB_DIR, load_folder
from voiceagent.rag.screening import make_screen
from voiceagent.rag.store import ingest_document, prune_documents

DEMO = Path(__file__).resolve().parent.parent / "data" / "demo"
SCENARIO_KEY = "reception"


async def main() -> None:
    settings = get_settings()
    engine = create_engine(settings)
    embedder = build_embedder(settings)
    decisions = build_decision_model(settings)
    screen = make_screen(decisions)
    spec = ScenarioSpec.model_validate_json((DEMO / "scenario.json").read_text("utf-8"))
    async with create_session_factory(engine)() as s:
        tenant = await get_or_create_tenant(s, settings.demo_tenant_slug, spec.business.name)
        sc = await upsert_scenario(
            s, tenant, key=SCENARIO_KEY, spec=json.loads(spec.model_dump_json())
        )
        print(f"scenario {sc.key} v{sc.version}")
        # PDF / HTML / markdown, parsed to markdown (rag/parsing.py) before chunking
        docs = load_folder(KB_DIR)
        if removed := await prune_documents(s, tenant.id, keep={t for t, _, _ in docs}):
            print(f"kb: removed {removed} document(s) no longer in {KB_DIR.name}/")
        for title, md, source in docs:
            doc = await ingest_document(
                s, embedder, tenant_id=tenant.id, title=title, markdown=md,
                source=source, screen=screen,
            )  # fmt: skip
            print(f"kb {doc.title} ingested")
        await s.commit()
    await embedder.aclose()
    await decisions.aclose()
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
