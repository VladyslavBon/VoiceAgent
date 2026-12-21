"""Build STT / LLM / TTS from config, wrapped in FallbackAdapters.

Each provider is one line in a registry, so swapping or adding a provider is a config
change (`LLM_CHAIN=google,groq`), not a code change. With 2+ providers in a chain the
session automatically fails over when the primary errors or times out.
"""

from collections.abc import Callable

from livekit.agents import NOT_GIVEN, llm, stt, tts, vad
from livekit.plugins import deepgram, google, groq, openai

from voiceagent.agent.tts_piper import PiperTTS
from voiceagent.core.config import Settings
from voiceagent.core.logging import get_logger

log = get_logger("voiceagent.providers")


class ProviderConfigError(RuntimeError):
    pass


def _key(settings: Settings, name: str) -> str | None:
    secret = getattr(settings, f"{name}_api_key", None)
    return secret.get_secret_value() if secret else None


def _llm_factories(s: Settings) -> dict[str, Callable[[], llm.LLM | None]]:
    def _groq() -> llm.LLM | None:
        if not (key := _key(s, "groq")):
            return None
        # gpt-oss is a reasoning model; low effort keeps time-to-first-token small.
        extra = {"reasoning_effort": "low"} if s.groq_llm_model.startswith("openai/gpt-oss") else {}
        return groq.LLM(model=s.groq_llm_model, api_key=key, temperature=0.3, **extra)  # type: ignore[arg-type]

    def _openrouter() -> llm.LLM | None:
        if not (key := _key(s, "openrouter")):
            return None
        order = [p.strip() for p in s.openrouter_providers.split(",") if p.strip()]
        built = openai.LLM.with_openrouter(
            model=s.openrouter_llm_model,
            api_key=key,
            app_name="VoiceAgent",
            # Only the listed providers: OpenRouter's own fallback could land on a slow
            # one, and our FallbackAdapter already handles failover.
            provider={"order": order, "allow_fallbacks": False} if order else None,
            temperature=0.3,
            # gpt-oss reasons before answering; low effort keeps time-to-first-token small
            reasoning_effort=(
                "low" if s.openrouter_llm_model.startswith("openai/gpt-oss") else NOT_GIVEN
            ),
        )
        # Output cap per request (FinOps, stage 11): gpt-oss sometimes degenerates into
        # "......" for thousands of tokens; one such eval case cost a third of the suite.
        # with_openrouter() has no parameter for it, the LLM options do.
        built._opts.max_completion_tokens = s.llm_max_output_tokens
        return built

    def _google() -> llm.LLM | None:
        if not (key := _key(s, "google")):
            return None
        return google.LLM(model=s.google_llm_model, api_key=key, temperature=0.3)

    return {
        "openrouter": _openrouter,
        "groq": _groq,
        "google": _google,
    }


LLM_PROVIDERS = ("openrouter", "groq", "google")


def _stt_factories(s: Settings) -> dict[str, Callable[[], stt.STT | None]]:
    def _deepgram() -> stt.STT | None:
        if not (key := _key(s, "deepgram")):
            return None
        return deepgram.STT(model=s.deepgram_model, language=s.agent_language, api_key=key)

    def _groq() -> stt.STT | None:
        if not (key := _key(s, "groq")):
            return None
        return groq.STT(model=s.groq_stt_model, language=s.agent_language, api_key=key)

    return {"deepgram": _deepgram, "groq": _groq}


def _tts_factories(s: Settings) -> dict[str, Callable[[], tts.TTS | None]]:
    return {"piper": lambda: PiperTTS(s.piper_model_path)}


def _build_chain[T](
    kind: str, names: list[str], factories: dict[str, Callable[[], T | None]]
) -> list[T]:
    built: list[T] = []
    for name in names:
        if name not in factories:
            raise ProviderConfigError(f"unknown {kind} provider {name!r}; known: {list(factories)}")
        instance = factories[name]()
        if instance is None:
            log.warning("provider_skipped_no_api_key", kind=kind, provider=name)
            continue
        built.append(instance)
    if not built:
        raise ProviderConfigError(
            f"no usable {kind} provider in {names}: set the API key(s) in .env"
        )
    log.info("provider_chain", kind=kind, providers=[n for n in names if n in factories])
    return built


def build_llm(settings: Settings, chain_override: list[str] | None = None) -> llm.LLM:
    names = chain_override or settings.llm_providers
    chain = _build_chain("llm", names, _llm_factories(settings))
    if len(chain) == 1:
        return chain[0]
    # first_token_timeout: a provider that is "up" but slow is as bad as one that is down.
    return llm.FallbackAdapter(chain, attempt_timeout=8.0, first_token_timeout=3.0)


def build_stt(settings: Settings, vad_model: vad.VAD) -> stt.STT:
    chain = _build_chain("stt", settings.stt_providers, _stt_factories(settings))
    if len(chain) == 1:
        return chain[0]
    # Non-streaming STTs (Groq Whisper) need VAD to cut audio into utterances.
    return stt.FallbackAdapter(chain, vad=vad_model)


def build_tts(settings: Settings) -> tts.TTS:
    chain = _build_chain("tts", settings.tts_providers, _tts_factories(settings))
    if len(chain) == 1:
        return chain[0]
    return tts.FallbackAdapter(chain)


def build_decision_model(settings: Settings) -> llm.DecisionModel:
    """Guardrail / KB-screening decisions, in GUARDRAIL_CHAIN order (stage 11 comparison on
    data/evals/guardrail_cases.jsonl): Gemini's DecisionModel 28/28 at ~255 ms (free
    tier); gpt-oss-120b with JSON probabilities 27/28 at ~340 ms (the local qwen3 4B with
    logprobs it replaced: 26/28 at ~760 ms). Providers without a key are skipped."""
    from voiceagent.decisions.structured_model import StructuredDecisionModel

    models: list[llm.DecisionModel] = []
    for name in settings._split(settings.guardrail_chain):
        if name == "google" and (key := _key(settings, "google")):
            models.append(google.DecisionModel(api_key=key))
        elif name == "openrouter" and (key := _key(settings, "openrouter")):
            models.append(
                StructuredDecisionModel(
                    model=settings.openrouter_llm_model,
                    api_key=key,
                    extra_body={
                        "provider": {"order": ["groq"], "allow_fallbacks": True},
                        "reasoning": {"effort": "low"},
                    },
                )
            )
    if not models:
        raise RuntimeError(
            f"no decision model available for GUARDRAIL_CHAIN={settings.guardrail_chain}"
        )
    if len(models) == 1:
        return models[0]
    return llm.DecisionModelFallbackAdapter(models, attempt_timeout=2.0)


def build_llm_list(settings: Settings, names: list[str]) -> list[llm.LLM]:
    """Individual LLMs in order (no FallbackAdapter): for offline jobs that run their own
    fallback, e.g. structured-output decisions with per-model validation and repair."""
    return _build_chain("llm", names, _llm_factories(settings))


def build_judge(settings: Settings, name: str) -> llm.LLM | None:
    """Eval judge: a provider name, "openrouter:<model>" (any OpenRouter model, paid, no
    free-tier daily cap), or "none"."""
    if name == "none":
        return None
    if name.startswith("openrouter:"):
        if not (key := _key(settings, "openrouter")):
            raise ProviderConfigError("OPENROUTER_API_KEY is not set")
        return openai.LLM.with_openrouter(
            model=name.removeprefix("openrouter:"), api_key=key, temperature=0
        )
    return build_llm_list(settings, [name])[0]
