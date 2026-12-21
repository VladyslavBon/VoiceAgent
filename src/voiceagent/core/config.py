"""Application settings, loaded from environment variables and `.env`."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, RedisDsn, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["local", "test", "prod"] = "local"
    log_level: str = "INFO"
    log_json: bool = False

    database_url: PostgresDsn = Field(
        default=PostgresDsn("postgresql+asyncpg://voice:voice@localhost:5432/voice"),
    )
    db_echo: bool = False
    db_pool_size: int = 10

    redis_url: RedisDsn = Field(default=RedisDsn("redis://localhost:6379/0"))

    livekit_url: str = "http://localhost:7880"
    livekit_api_key: str = "devkey"
    livekit_api_secret: SecretStr = SecretStr("secret")

    health_check_timeout_s: float = 2.0

    # --- Voice agent providers -------------------------------------------------------
    # Comma-separated, in priority order. The first is primary, the rest are fallbacks.
    # Providers without an API key are skipped (with a warning).
    llm_chain: str = "openrouter,groq,google"
    stt_chain: str = "deepgram,groq"
    tts_chain: str = "piper"

    groq_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    deepgram_api_key: SecretStr | None = None

    agent_language: str = "en"
    # gpt-oss-120b glues several replies into one when tools are attached (and sometimes
    # calls end_call on its own); qwen3.8 is clean with tools and has lower TTFT.
    groq_llm_model: str = "openai/gpt-oss-120b"
    # OpenRouter: one prepaid balance for many models. For an open model, `order` pins the
    # serving providers (fast ones first); the price is that provider's own.
    openrouter_llm_model: str = "openai/gpt-oss-120b"
    openrouter_providers: str = "groq,cerebras"
    llm_max_output_tokens: int = 600  # reasoning + a one-or-two sentence reply
    google_llm_model: str = "gemini-3.1-flash-lite"  # fast, no thinking; fine as fallback
    # KB retrieval (see README): embeddings through OpenRouter,
    # candidates reranked by a cross-encoder on OpenRouter. Empty RERANK_MODEL = vector
    # search with a distance threshold only. Changing the embedding model needs a KB
    # re-index, which ingest does by itself; its dimension is db.models.EMBEDDING_DIM.
    embedding_model: str = "openai/text-embedding-3-small"  # via OpenRouter, 768-d
    # Voyage rerank-2.5-lite (listed as mongodb/ on OpenRouter): 43/43 hit@1 on the
    # benchmark vs 41/43 for Cohere rerank-4-fast. The floor only drops off-domain
    # questions: no threshold separates "no answer" cleanly (best answerable passage can
    # score 0.39, an unanswerable question 0.51), so that stays the LLM's job.
    rerank_model: str = "mongodb/rerank-2.5-lite"
    rerank_min_score: float = 0.35
    rerank_timeout_s: float = 1.5
    guardrails_enabled: bool = True
    # System prompt version (agent/prompts.py): "default" or "compact" (stage 11 test).
    prompt_variant: str = "compact"
    # Retention (scripts/retention.py): transcripts are the most sensitive data we keep.
    transcript_retention_days: int = 30
    callback_contact_retention_days: int = 90
    guardrail_chain: str = "google,openrouter"  # in-call guardrails + KB screening
    decision_chain: str = "openrouter,google"  # post-call Decision API (structured output)
    deepgram_model: str = "nova-3"
    groq_stt_model: str = "whisper-large-v3-turbo"
    piper_model_path: str = "models/piper/en_US-lessac-medium.onnx"

    # Turn-taking profile (see agent/turn_profiles.py); a call can override it via
    # job metadata {"profile": ...}.
    turn_profile: str = "tuned"
    # Call lifecycle: "away" after this much mutual silence, N "still there?" prompts,
    # then hang up. Hard cap on call length.
    user_away_timeout_s: float = 8.0
    max_away_prompts: int = 2
    max_call_duration_s: float = 600.0
    # Capacity. Worker: LiveKit load_fnc = active jobs / max (provider rate limits).
    worker_max_concurrent_calls: int = 3
    tenant_max_concurrent_calls: int = 2  # per tenant, across all API/worker instances
    # Spend cap per tenant per local day (list-price calls.cost_usd); tenants.settings
    # "daily_budget_usd" overrides it, 0 = unlimited. ~$0.01 per call-minute today.
    tenant_daily_budget_usd: float = 2.0
    slot_join_ttl_s: float = 60.0  # reservation until the agent joins the room
    drain_timeout_s: int = 900  # deploy: let active calls finish before the worker exits
    prometheus_port: int = 9464  # worker /metrics

    # Tracing (OpenTelemetry -> Langfuse). Off unless both keys are set.
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"  # EU region
    # Conversation text in spans. Fine for test calls; turn off for real callers' data.
    tracing_allow_pii: bool = True
    agent_name: str = "voice-agent"  # explicit dispatch name

    # Security. The admin token guards every API endpoint except health, the call page
    # and POST /web-calls; unset, those endpoints refuse (503) instead of running open.
    admin_token: SecretStr | None = None
    # Fernet keys for phone numbers at rest, comma-separated: the first encrypts, all
    # decrypt (rotation). Generate: python -c "from cryptography.fernet import Fernet;
    # print(Fernet.generate_key().decode())"
    data_encryption_key: SecretStr | None = None
    # Public POST /web-calls: calls per client IP per hour (each one spends LLM money).
    web_calls_per_ip_per_hour: int = 20
    demo_tenant_slug: str = "demo-salon"

    @staticmethod
    def _split(chain: str) -> list[str]:
        return [p.strip().lower() for p in chain.split(",") if p.strip()]

    @property
    def llm_providers(self) -> list[str]:
        return self._split(self.llm_chain)

    @property
    def stt_providers(self) -> list[str]:
        return self._split(self.stt_chain)

    @property
    def tts_providers(self) -> list[str]:
        return self._split(self.tts_chain)


@lru_cache
def get_settings() -> Settings:
    return Settings()
