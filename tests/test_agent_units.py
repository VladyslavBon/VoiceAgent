import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import jwt
import pytest
from livekit.agents import ChatMessage, llm, stt
from pydantic import SecretStr

from voiceagent.agent.providers import ProviderConfigError, build_llm, build_stt
from voiceagent.agent.recorder import _latency_payload, turn_from_message
from voiceagent.agent.worker import parse_job_metadata
from voiceagent.api.routers.calls import mint_web_token
from voiceagent.core.config import Settings
from voiceagent.domain.enums import Speaker

PIPER_MODEL = Path("models/piper/uk_UA-lada-medium.onnx")


def _settings(**kw: object) -> Settings:
    base: dict[str, object] = {
        "groq_api_key": None,
        "google_api_key": None,
        "deepgram_api_key": None,
    }
    base.update(kw)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg, arg-type]


# --- providers ---------------------------------------------------------------------------
def test_no_keys_is_a_clear_config_error() -> None:
    with pytest.raises(ProviderConfigError, match="no usable llm provider"):
        build_llm(_settings(llm_chain="groq,google"))


def test_single_llm_is_used_directly_and_missing_keys_are_skipped() -> None:
    built = build_llm(_settings(groq_api_key=SecretStr("k"), llm_chain="groq,google"))
    assert not isinstance(built, llm.FallbackAdapter)
    assert type(built).__module__.startswith("livekit.plugins.groq")


def test_two_llms_are_wrapped_in_fallback_in_chain_order() -> None:
    built = build_llm(
        _settings(
            groq_api_key=SecretStr("k"), google_api_key=SecretStr("k"), llm_chain="google,groq"
        )
    )
    assert isinstance(built, llm.FallbackAdapter)
    assert [type(x).__module__.split(".")[2] for x in built._llm_instances] == ["google", "groq"]


def test_chain_can_be_overridden_per_call() -> None:
    s = _settings(openrouter_api_key=SecretStr("k"), groq_api_key=SecretStr("k"))
    assert isinstance(build_llm(s), llm.FallbackAdapter)  # default chain openrouter,groq,google
    one = build_llm(s, ["groq"])
    assert not isinstance(one, llm.FallbackAdapter)
    assert one.model == s.groq_llm_model


def test_metadata_carries_llm_chain() -> None:
    meta = parse_job_metadata('{"call_id": null, "profile": "vad", "llm": "google"}')
    assert (meta.profile, meta.llm) == ("vad", "google")


def test_unknown_provider_rejected() -> None:
    with pytest.raises(ProviderConfigError, match="unknown llm provider 'openai'"):
        build_llm(_settings(groq_api_key=SecretStr("k"), llm_chain="openai"))


def test_no_keys_fails_loudly_and_keyless_providers_are_skipped() -> None:
    with pytest.raises(ProviderConfigError, match="no usable llm provider"):
        build_llm(_settings())
    built = build_llm(_settings(google_api_key=SecretStr("k")))
    assert not isinstance(built, llm.FallbackAdapter)  # only google has a key


def test_openrouter_pins_fast_providers() -> None:
    built = build_llm(_settings(openrouter_api_key=SecretStr("k")), ["openrouter"])
    assert built.model == "openai/gpt-oss-120b"
    body = built._opts.extra_body  # type: ignore[attr-defined]
    assert body["provider"] == {"order": ["groq", "cerebras"], "allow_fallbacks": False}
    assert built._opts.max_completion_tokens == 600  # type: ignore[attr-defined]


def test_stt_fallback_chain() -> None:
    from livekit.plugins import silero

    built = build_stt(
        _settings(deepgram_api_key=SecretStr("k"), groq_api_key=SecretStr("k")), silero.VAD.load()
    )
    assert isinstance(built, stt.FallbackAdapter)


# --- piper -------------------------------------------------------------------------------
@pytest.mark.skipif(not PIPER_MODEL.exists(), reason="piper voice not downloaded")
async def test_piper_synthesizes_ukrainian_audio() -> None:
    from voiceagent.agent.tts_piper import PiperTTS

    tts = PiperTTS(PIPER_MODEL)
    samples = 0
    async with tts.synthesize("Good afternoon! How can I help you today?") as stream:
        async for ev in stream:
            samples += ev.frame.samples_per_channel
    assert samples / tts.sample_rate > 1.0  # > 1 s of speech


def test_piper_missing_model_explains_how_to_download(tmp_path: Path) -> None:
    from voiceagent.agent.tts_piper import PiperTTS

    with pytest.raises(FileNotFoundError, match="download_voices"):
        PiperTTS(tmp_path / "nope.onnx")


# --- recorder mapping --------------------------------------------------------------------
def test_assistant_message_becomes_agent_turn_with_latency() -> None:
    msg = ChatMessage(role="assistant", content=["Good afternoon!"], interrupted=True)
    msg.metrics = {"e2e_latency": 0.8421, "llm_node_ttft": 0.31, "started_speaking_at": 1.7e9}
    call_id = uuid.uuid4()
    turn = turn_from_message(call_id, 3, msg)
    assert turn is not None
    assert (turn.speaker, turn.seq, turn.interrupted) == (Speaker.AGENT, 3, True)
    assert turn.response_latency_ms == 842
    assert _latency_payload(msg) == {
        "role": "assistant",
        "llm_node_ttft": 0.31,
        "e2e_latency": 0.8421,
    }


def test_empty_and_system_messages_are_not_turns() -> None:
    assert turn_from_message(uuid.uuid4(), 1, ChatMessage(role="user", content=["  "])) is None
    assert turn_from_message(uuid.uuid4(), 1, ChatMessage(role="system", content=["x"])) is None


# --- dispatch ----------------------------------------------------------------------------
def test_web_token_dispatches_agent_with_call_id() -> None:
    s = _settings()
    call_id = uuid.uuid4()
    token = mint_web_token(s, room="call-x", call_id=call_id)
    claims = jwt.decode(
        token,
        s.livekit_api_secret.get_secret_value(),
        algorithms=["HS256"],
        options={"verify_aud": False},
    )
    assert claims["video"]["room"] == "call-x"
    agents = claims["roomConfig"]["agents"]
    assert agents[0]["agentName"] == s.agent_name
    assert parse_job_metadata(agents[0]["metadata"]).call_id == call_id

    tuned = mint_web_token(s, room="call-x", call_id=call_id, profile="vad")
    claims = jwt.decode(
        tuned,
        s.livekit_api_secret.get_secret_value(),
        algorithms=["HS256"],
        options={"verify_aud": False},
    )
    assert parse_job_metadata(claims["roomConfig"]["agents"][0]["metadata"]).profile == "vad"


def test_bad_metadata_is_ignored() -> None:
    assert parse_job_metadata(None).call_id is None
    assert parse_job_metadata('{"nope": 1}').call_id is None
    assert parse_job_metadata("not json").call_id is None
    assert parse_job_metadata('["list"]').call_id is None
    assert parse_job_metadata('{"call_id": "x"}').call_id is None


async def test_recorder_logs_llm_failover_events() -> None:
    from livekit.agents.llm.fallback_adapter import AvailabilityChangedEvent

    from voiceagent.agent.recorder import CallRecorder
    from voiceagent.domain.enums import CallEventType

    adapter = build_llm(
        _settings(
            groq_api_key=SecretStr("k"), google_api_key=SecretStr("k"), llm_chain="groq,google"
        )
    )
    assert isinstance(adapter, llm.FallbackAdapter)
    rec = CallRecorder(call_id=uuid.uuid4(), session_factory=None)  # type: ignore[arg-type]
    rec.watch_providers(adapter)

    groq_llm = adapter._llm_instances[0]
    adapter.emit(
        "llm_availability_changed", AvailabilityChangedEvent(llm=groq_llm, available=False)
    )

    ev = rec._queue.get_nowait()
    assert ev.type is CallEventType.PROVIDER_FALLBACK
    assert ev.payload["kind"] == "llm"
    assert ev.payload["available"] is False
    assert ev.payload["provider"].endswith(groq_llm.model)


async def test_tts_text_is_normalized_across_chunks() -> None:
    from voiceagent.agent.speech_text import normalize_for_tts

    async def chunks() -> AsyncIterator[str]:
        for c in ["Twenty\u2011first at six", "...", "...", " Please pick a time.", ".."]:
            yield c

    out = "".join([c async for c in normalize_for_tts(chunks())])
    assert out == "Twenty-first at six. Please pick a time."
