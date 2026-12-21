from fastapi import APIRouter, Request, Response, status

from voiceagent.api.health import (
    HealthReport,
    check_livekit,
    check_postgres,
    check_redis,
    run_checks,
)

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def live() -> dict[str, str]:
    """Liveness: the process is up. No dependency calls (cheap, for k8s livenessProbe)."""
    return {"status": "ok"}


@router.get("/ready", response_model=HealthReport)
async def ready(request: Request, response: Response) -> HealthReport:
    """Readiness: Postgres, Redis and LiveKit reachable. 503 if any is down."""
    st = request.app.state
    report = await run_checks(
        {
            "postgres": lambda: check_postgres(st.engine),
            "redis": lambda: check_redis(st.redis),
            "livekit": lambda: check_livekit(st.livekit),
        },
        timeout_s=st.settings.health_check_timeout_s,
    )
    if report.status != "ok":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return report
