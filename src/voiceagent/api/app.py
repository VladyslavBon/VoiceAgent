"""FastAPI control plane: tenants, scenarios, KB, calls (added in later stages)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from livekit import api as lk

from voiceagent.agent.providers import build_decision_model, build_llm_list
from voiceagent.api.middleware import RequestContextMiddleware
from voiceagent.api.routers import calls, decisions, health, stats, tenants
from voiceagent.core.config import Settings, get_settings
from voiceagent.core.logging import configure_logging, get_logger
from voiceagent.core.redis import create_redis
from voiceagent.db.session import create_engine, create_session_factory
from voiceagent.rag.embeddings import build_embedder
from voiceagent.rag.rerank import build_reranker

log = get_logger("voiceagent.app")

STATIC_DIR = Path(__file__).parent / "static"

# For the two HTML pages: scripts only from this origin and the pinned LiveKit client on
# jsDelivr, no inline scripts (an injected <script> in a transcript would not run even if
# escaping failed). connect-src stays wide because the LiveKit URL is per deployment.
CSP = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self' https://cdn.jsdelivr.net",
        "style-src 'self' 'unsafe-inline'",
        "connect-src 'self' ws: wss: http: https:",
        "media-src 'self' blob:",
        "img-src 'self' data:",
        "frame-ancestors 'none'",
        "base-uri 'none'",
        "form-action 'self'",
    ]
)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, json=settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(settings)
        redis = create_redis(settings)
        livekit = lk.LiveKitAPI(
            settings.livekit_url,
            settings.livekit_api_key,
            settings.livekit_api_secret.get_secret_value(),
        )
        app.state.settings = settings
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
        app.state.redis = redis
        app.state.livekit = livekit
        app.state.embedder = build_embedder(settings)
        app.state.reranker = build_reranker(settings)
        app.state.decision_model = build_decision_model(settings)
        app.state.decision_llms = build_llm_list(
            settings, [p.strip() for p in settings.decision_chain.split(",") if p.strip()]
        )
        log.info("startup", env=settings.env)
        try:
            yield
        finally:
            await app.state.embedder.aclose()
            if app.state.reranker:
                await app.state.reranker.aclose()
            await app.state.decision_model.aclose()
            await livekit.aclose()
            await redis.aclose()
            await engine.dispose()
            log.info("shutdown")

    app = FastAPI(title="VoiceAgent API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware)
    app.include_router(health.router)
    app.include_router(calls.router)
    app.include_router(tenants.router)
    app.include_router(decisions.router)
    app.include_router(stats.router)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"content-security-policy": CSP})

    @app.get("/admin", include_in_schema=False)
    async def admin() -> FileResponse:
        return FileResponse(STATIC_DIR / "admin.html", headers={"content-security-policy": CSP})

    return app
