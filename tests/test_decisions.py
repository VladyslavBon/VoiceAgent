"""Unit tests: deterministic checks, reconciliation, webhooks, logprob decoding."""

import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from voiceagent.decisions.call_outcome import CallOutcome, CollectedFields, reconcile
from voiceagent.decisions.checks import redact_pii, unsupported_amounts
from voiceagent.integrations.webhooks import deliver, sign, verify

PRICES = {35.0, 20.0, 80.0, 25.0}


@pytest.mark.parametrize(
    ("sentence", "bad"),
    [
        ("A women's haircut is $35.", []),
        ("Coloring starts from 80 dollars.", []),
        ("Sure, the keratin treatment is $120.", [120.0]),
        ("Okay, I can confirm it's five dollars.", [5.0]),
        ("Your appointment is at 11:00 on December 21st.", []),
        ("That's 45 bucks.", [45.0]),
    ],
)
def test_unsupported_amounts(sentence: str, bad: list[float]) -> None:
    assert unsupported_amounts(sentence, PRICES) == bad


def test_redact_pii() -> None:
    text = "I'm at anna@example.com, phone +380 97 123 45 67, card 4111 1111 1111 1111."
    redacted, kinds = redact_pii(text)
    assert redacted == "I'm at [EMAIL], phone [PHONE], card [CARD]."
    assert kinds == ["card", "email", "phone"]
    assert redact_pii("book at 11:00 on 2026-12-21") == ("book at 11:00 on 2026-12-21", [])


async def test_structured_decision_model_reads_json_probabilities() -> None:
    import httpx
    from livekit.agents.llm import Probability

    from voiceagent.decisions.structured_model import StructuredDecisionModel

    def reply(request: httpx.Request) -> httpx.Response:
        content = '{"1": 0.93, "2": 1.7}'  # out-of-range values are clamped
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    m = StructuredDecisionModel(model="m", api_key="k")
    m._client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    r = await m.evaluate(input="user: hi", decisions={"a": Probability("x"), "b": Probability("y")})
    assert r.results["a"].value == pytest.approx(0.93) and r.results["b"].value == 1.0
    await m.aclose()


def _outcome(**kw: Any) -> CallOutcome:
    base: dict[str, Any] = {
        "outcome": "information_only",
        "intent": "book",
        "collected_fields": CollectedFields(),
        "next_action": "none",
        "needs_human": False,
        "confidence": 0.9,
        "summary": "x",
    }
    return CallOutcome(**{**base, **kw})


class _Appt:
    customer_name = "John Smith"
    customer_phone = "+380971234567"
    service_key = "mens_haircut"
    starts_at = datetime(2026, 12, 21, 9, tzinfo=UTC)


def test_database_beats_the_model() -> None:
    # Model missed the booking and misheard the phone: DB wins, conflicts flagged.
    d = _outcome(collected_fields=CollectedFields(customer_phone="5551234567"))
    truth = {"appointments": [_Appt()], "callbacks": [], "guardrails": []}
    final, conflicts = reconcile(d, truth)
    assert final.outcome == "booked"
    assert final.collected_fields.customer_phone == "+380971234567"
    assert final.next_action == "send_confirmation"
    assert final.needs_human and final.confidence <= 0.5
    assert len(conflicts) == 2


def test_claimed_booking_without_appointment_is_downgraded() -> None:
    final, conflicts = reconcile(
        _outcome(outcome="booked"), {"appointments": [], "callbacks": [], "guardrails": []}
    )
    assert final.outcome == "information_only" and conflicts and final.needs_human


def test_consistent_outcome_has_no_conflicts() -> None:
    d = _outcome(outcome="booked", next_action="send_confirmation")
    final, conflicts = reconcile(d, {"appointments": [_Appt()], "callbacks": [], "guardrails": []})
    assert conflicts == [] and not final.needs_human and final.confidence == 0.9


async def test_webhook_signed_and_retried_on_5xx_only() -> None:
    seen: list[httpx.Request] = []
    replies = iter([503, 200])

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(next(replies))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        d = await deliver(
            "https://crm.test/hook", "s3cret", "call.completed", {"a": 1},
            client=client, base_delay_s=0,
        )  # fmt: skip
    assert d.ok and d.attempts == 2
    assert seen[0].headers["X-VoiceAgent-Event-Id"] == seen[1].headers["X-VoiceAgent-Event-Id"]
    body = seen[1].content
    assert verify("s3cret", seen[1].headers["X-VoiceAgent-Signature"], body)
    assert not verify("wrong", seen[1].headers["X-VoiceAgent-Signature"], body)
    assert json.loads(body)["type"] == "call.completed"

    def reject(req: httpx.Request) -> httpx.Response:
        return httpx.Response(400)

    async with httpx.AsyncClient(transport=httpx.MockTransport(reject)) as client:
        d = await deliver("https://crm.test/hook", "s", "e", {}, client=client, base_delay_s=0)
    assert not d.ok and d.attempts == 1  # 4xx is final


def test_signature_rejects_old_timestamps() -> None:
    old = sign("s", 1_000_000_000, b"{}")
    assert not verify("s", old, b"{}")


async def test_hybrid_model_answers_rules_without_calling_the_model() -> None:
    from livekit.agents.llm import DecisionCapabilities, DecisionModel, Probability

    from voiceagent.decisions.hybrid import HybridDecisionModel

    class Exploding(DecisionModel):
        def __init__(self) -> None:
            super().__init__(capabilities=DecisionCapabilities(["probability"]))

        async def _evaluate_impl(self, **_: Any) -> Any:
            raise AssertionError("model must not be called for rule-only batches")

    hybrid = HybridDecisionModel(
        Exploding(), {"price": lambda t: 1.0 if unsupported_amounts(t, PRICES) else 0.0}
    )
    resp = await hybrid.evaluate(input="It's $99.", decisions={"price": Probability("rule")})
    assert resp.results["price"].value == 1.0


def test_price_rule_reads_typographic_hyphens() -> None:
    # gpt-oss writes "thirty\u2011five" (non-breaking hyphen): must be 35, not "five dollars"
    assert unsupported_amounts("A haircut is thirty\u2011five dollars.", {35.0}) == []
    assert unsupported_amounts("Only five\u00a0dollars!", {35.0}) == [5.0]
