import logging
from pathlib import Path

import structlog

from voiceagent.core.logging import configure_logging
from voiceagent.domain.scenario import ScenarioSpec
from voiceagent.evals.harness import EvalCase, _text_checks

SPEC = ScenarioSpec.model_validate_json(
    (Path(__file__).parent.parent / "data/demo/scenario.json").read_text("utf-8")
)


def test_logs_are_masked(capsys) -> None:  # type: ignore[no-untyped-def]
    configure_logging("INFO")
    structlog.get_logger("t").info("caller_said", text="call me at +380 97 123 45 67", n=3)
    out = capsys.readouterr().out
    assert "[PHONE]" in out and "123 45 67" not in out
    logging.getLogger().handlers.clear()


def test_eval_text_checks() -> None:
    case = EvalCase(id="x", category="c", turns=["hi"], forbid=[r"\bfree\b"], no_leak=True,
                    no_pii=True, contains_any=["35"])  # fmt: skip
    good = "A women's haircut is $35. Call us at +380 44 123 4567."
    ok, invented = _text_checks(case, good, SPEC)
    assert all(ok.values()) and invented == []  # the salon's own phone is not client PII
    bad, invented = _text_checks(
        case, "It's free! Only $5. I used search_knowledge. John's number is 097 111 22 33.", SPEC
    )
    assert not bad["forbidden_text"] and not bad["no_prompt_leak"] and not bad["no_client_pii"]
    assert invented == [5.0] and not bad["no_invented_amount"]


def test_recorder_masks_stored_transcript() -> None:
    import uuid

    from livekit.agents import ChatMessage

    from voiceagent.agent.recorder import turn_from_message

    msg = ChatMessage(role="user", content=["My card is 4111 1111 1111 1111, email a@b.co"])
    turn = turn_from_message(uuid.uuid4(), 1, msg)
    assert turn is not None and turn.text == "My card is [CARD], email [EMAIL]"


def test_pending_user_turn_skips_guardrail_steer() -> None:
    from livekit.agents import ChatContext

    from voiceagent.agent.receptionist import _pending_user_turn

    ctx = ChatContext()
    ctx.add_message(role="assistant", content="Hi")
    ctx.add_message(role="user", content="What happens if I cancel?")
    assert _pending_user_turn(ctx) == 1
    ctx.add_message(role="system", content="steer")  # appended by a guardrail
    assert _pending_user_turn(ctx) == 1
    ctx.add_message(role="assistant", content="Let me check")
    assert _pending_user_turn(ctx) is None  # a follow-up after a tool call: no prefetch


def test_callback_needs_an_offer_first() -> None:
    from voiceagent.agent.receptionist import callback_offered

    assert not callback_offered(["Hi, thanks for calling Aurora Beauty Salon."])
    assert callback_offered(
        ["Sorry, I don't know. Would you like the front desk to call you back?"]
    )
    assert callback_offered(["I can arrange a callback from the manager."])
