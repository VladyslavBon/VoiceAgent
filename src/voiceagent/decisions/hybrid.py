"""One LiveKit DecisionModel that answers some decisions with deterministic rules and
delegates the rest to a model.

A DecisionGuardrail has a single model for all its checks. Per-sentence checks run on
every sentence the agent speaks, so they must be near-free: those are rules (regex over
the text, microseconds). Judgement calls (prompt injection, abuse) go to the model.
If a batch is all rules, no model request is made at all.
"""

from collections.abc import Callable, Mapping
from typing import Any

from livekit import rtc
from livekit.agents import APIConnectOptions, llm
from livekit.agents.llm import Decision, DecisionResponse, Probability, ProbabilityResult

Rule = Callable[[str], float]


class HybridDecisionModel(llm.DecisionModel):
    def __init__(self, inner: llm.DecisionModel, rules: Mapping[str, Rule]) -> None:
        super().__init__(capabilities=inner.capabilities)
        self._inner = inner
        self._rules = dict(rules)

    @property
    def model(self) -> str:
        return f"rules+{self._inner.model}"

    @property
    def provider(self) -> str:
        return self._inner.provider

    async def _evaluate_impl(
        self,
        *,
        input: str,
        decisions: Mapping[str, Decision],
        conn_options: APIConnectOptions,
        extra_headers: Mapping[str, str],
        audio: rtc.AudioFrame | None = None,
    ) -> DecisionResponse:
        results: dict[str, Any] = {}
        for name, d in decisions.items():
            if name in self._rules and isinstance(d, Probability):
                results[name] = ProbabilityResult(value=self._rules[name](input))
        rest = {k: v for k, v in decisions.items() if k not in results}
        if not rest:
            return DecisionResponse(results=results, model=self.model, provider="rules")
        resp = await self._inner.evaluate(input=input, decisions=rest, conn_options=conn_options)
        resp.results.update(results)
        return resp

    async def aclose(self) -> None:
        await self._inner.aclose()
