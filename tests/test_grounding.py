import pytest

from voiceagent.domain.grounding import name_is_grounded, phone_is_grounded, spoken_digits


@pytest.mark.parametrize(
    ("text", "digits"),
    [
        ("Zero nine seven one two three. Four five. Six seven.", "0971234567"),
        ("oh nine seven, double five, 12", "0975512"),
        ("my number is 097 123 45 67", "0971234567"),
        ("triple seven and one", "7771"),
        ("no numbers here", ""),
    ],
)
def test_spoken_digits(text: str, digits: str) -> None:
    assert spoken_digits(text) == digits


def test_phone_said_across_turns_is_grounded() -> None:
    said = ["Zero nine seven one two three.", "Four five six seven."]
    assert phone_is_grounded("097 123 4567", said)
    assert phone_is_grounded("+380971234567", said)  # country code added by the model


def test_invented_phone_is_rejected() -> None:
    said = ["Zero nine seven one two three. Four five. Six seven.", "Yes. Correct."]
    assert not phone_is_grounded("5551234567", said)  # the example from the task prompt
    assert not phone_is_grounded("123", said)


def test_name_grounding() -> None:
    said = ["Hi, I'd like a haircut", "John Smith."]
    assert name_is_grounded("John Smith", said)
    assert not name_is_grounded("John Doe", said)
    assert not name_is_grounded("", said)


def test_leading_orphan_function_items_are_dropped() -> None:
    from livekit.agents import llm

    from voiceagent.agent.tasks import drop_leading_function_items

    ctx = llm.ChatContext()
    ctx.items.append(llm.FunctionCall(call_id="c1", name="book_appointment", arguments="{}"))
    ctx.items.append(llm.FunctionCallOutput(call_id="c0", name="x", output="", is_error=False))
    ctx.add_message(role="system", content="instructions")
    ctx.add_message(role="user", content="hi")
    ctx.items.append(llm.FunctionCall(call_id="c2", name="update_name", arguments="{}"))
    cleaned = drop_leading_function_items(ctx)
    assert [i.type for i in cleaned.items] == ["message", "message", "function_call"]
    assert len(ctx.items) == 5  # original untouched
