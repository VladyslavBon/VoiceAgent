"""Latency budget and cost over recent calls, computed in Postgres from stored events.

Prometheus (worker, :9464/metrics) is the live view; this is the queryable history,
filterable by the LLM chain and turn-taking profile each call recorded."""

from typing import Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy import text

from voiceagent.api.security import require_admin

router = APIRouter(prefix="/stats", tags=["stats"], dependencies=[Depends(require_admin)])

STAGES = (
    "e2e_latency",
    "llm_node_ttft",
    "tts_node_ttfb",
    "end_of_turn_delay",
    "transcription_delay",
)

_LATENCY_SQL = text(
    """
    WITH recent AS (
        SELECT id FROM calls WHERE started_at IS NOT NULL ORDER BY started_at DESC LIMIT :calls
    ), cfg AS (
        SELECT call_id, payload->>'llm' AS llm, payload->>'profile' AS profile
        FROM call_events WHERE type = 'state_change' AND payload ? 'profile'
    ), m AS (
        SELECT e.call_id, e.payload FROM call_events e JOIN recent r ON r.id = e.call_id
        -- each stage key lives on one role: EOU/STT on the user turn, LLM/TTS/e2e on
        -- the agent turn
        WHERE e.type = 'metrics' AND e.payload ? 'role'
    )
    SELECT coalesce(cfg.llm, '?') AS llm, s.stage, count(*) AS n,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY (m.payload->>s.stage)::float) AS p50,
           percentile_cont(0.95) WITHIN GROUP (ORDER BY (m.payload->>s.stage)::float) AS p95
    FROM m CROSS JOIN unnest(CAST(:stages AS text[])) AS s(stage)
    LEFT JOIN cfg ON cfg.call_id = m.call_id
    WHERE m.payload ? s.stage
    GROUP BY 1, 2 ORDER BY 1, 2
    """
)

_COST_SQL = text(
    """
    WITH recent AS (
        SELECT id, cost_usd, extract(epoch FROM ended_at - started_at) AS secs
        FROM calls WHERE cost_usd IS NOT NULL AND started_at IS NOT NULL
          AND ended_at IS NOT NULL
        ORDER BY started_at DESC LIMIT :calls
    ), cfg AS (
        SELECT call_id, payload->>'llm' AS llm
        FROM call_events WHERE type = 'state_change' AND payload ? 'profile'
    )
    SELECT coalesce(cfg.llm, '?') AS llm, count(*) AS calls,
           avg(cost_usd)::float AS usd_per_call,
           (sum(cost_usd) / nullif(sum(secs) / 60, 0))::float AS usd_per_minute,
           avg(secs)::float AS avg_seconds
    FROM recent LEFT JOIN cfg ON cfg.call_id = recent.id
    GROUP BY 1 ORDER BY 1
    """
)


@router.get("/latency")
async def latency(request: Request, calls: int = 50) -> dict[str, Any]:
    """p50/p95 per pipeline stage (seconds) over the last `calls` calls, by LLM chain.
    Budget: e2e p50 < 1.0 s, p95 < 1.8 s."""
    async with request.app.state.session_factory() as s:
        rows = (await s.execute(_LATENCY_SQL, {"calls": calls, "stages": list(STAGES)})).all()
    out: dict[str, Any] = {}
    for r in rows:
        out.setdefault(r.llm, {})[r.stage] = {
            "n": r.n, "p50": round(r.p50, 3), "p95": round(r.p95, 3)
        }  # fmt: skip
    return {"calls": calls, "budget": {"e2e_p50": 1.0, "e2e_p95": 1.8}, "by_llm": out}


@router.get("/cost")
async def cost(request: Request, calls: int = 50) -> dict[str, Any]:
    async with request.app.state.session_factory() as s:
        rows = (await s.execute(_COST_SQL, {"calls": calls})).all()
    return {
        "calls": calls,
        "by_llm": [
            {
                "llm": r.llm,
                "calls": r.calls,
                "usd_per_call": round(r.usd_per_call or 0, 5),
                "usd_per_minute": round(r.usd_per_minute or 0, 5),
                "avg_seconds": round(r.avg_seconds or 0, 1),
            }
            for r in rows
        ],
    }
