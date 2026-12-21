"""Prometheus metrics for calls, exported by the agent worker.

LiveKit's AgentServer already exports worker metrics (lk_agents_active_job_count,
lk_agents_worker_load, ...) on `prometheus_port`; these add what a voice product is
judged on: per-turn latency by pipeline stage, call outcomes, cost, failovers and
guardrail actions. On Linux jobs run in child processes: export PROMETHEUS_MULTIPROC_DIR
before the worker starts so these aggregate across processes.
"""

from prometheus_client import Counter, Histogram

# Seconds. The plan's budget: e2e p50 < 1 s, p95 < 1.8 s.
_BUCKETS = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 1.8, 2.5, 3.5, 5.0, 8.0)

TURN_LATENCY = Histogram(
    "voiceagent_turn_latency_seconds",
    "Per-turn latency by stage (e2e = end of user speech to first agent audio)",
    ["stage"],
    buckets=_BUCKETS,
)
CALLS = Counter("voiceagent_calls_total", "Finished calls", ["status", "end_reason"])
CALL_COST = Counter("voiceagent_call_cost_usd_total", "List-price cost of calls", ["kind"])
FALLBACKS = Counter(
    "voiceagent_provider_fallbacks_total",
    "Provider availability changes",
    ["kind", "available"],
)
GUARDRAIL_ACTIONS = Counter("voiceagent_guardrail_actions_total", "Guardrail actions", ["action"])

# Our stage names -> LiveKit ChatMessage.metrics keys.
STAGES = {
    "e2e": "e2e_latency",
    "llm_ttft": "llm_node_ttft",
    "tts_ttfb": "tts_node_ttfb",
    "end_of_turn": "end_of_turn_delay",
    "transcription": "transcription_delay",
}


def observe_turn(metrics: dict[str, float]) -> None:
    for stage, key in STAGES.items():
        if (v := metrics.get(key)) is not None:
            TURN_LATENCY.labels(stage).observe(v)
