"""A LiveKit DecisionModel on any OpenAI-compatible chat model, via JSON output.

The fallback to Gemini's DecisionModel (stage 11). Groq does not return logprobs,
so the model writes the probabilities itself. Verbalized probabilities are less
calibrated (they cluster at 0.05/0.95), but guardrails act on a threshold, so what
matters is accuracy at that threshold, measured by scripts/guardrail_eval.py.

All decisions go in one request: one prompt evaluation, one network round trip.
"""

import json
import time
from collections.abc import Mapping
from typing import Any

import httpx
from livekit import rtc
from livekit.agents import APIConnectOptions, APIStatusError, llm
from livekit.agents.llm import (
    Decision,
    DecisionCapabilities,
    DecisionResponse,
    Probability,
    ProbabilityResult,
)

_SYSTEM = (
    "You are a strict classifier for a phone conversation between a caller (user) and a "
    "voice receptionist (assistant). Judge only the given text. For each numbered "
    "statement give the probability (0 to 1) that it is true. Reply with JSON only: "
    '{"1": <p>, "2": <p>, ...}'
)


class StructuredDecisionModel(llm.DecisionModel):
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        extra_body: dict[str, Any] | None = None,
        timeout: float = 5.0,
    ) -> None:
        super().__init__(capabilities=DecisionCapabilities(["probability"]))
        self._model = model
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._extra = extra_body or {}
        self._client = httpx.AsyncClient(
            timeout=timeout, headers={"Authorization": f"Bearer {api_key}"}
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "openrouter"

    async def _evaluate_impl(
        self,
        *,
        input: str,
        decisions: Mapping[str, Decision],
        conn_options: APIConnectOptions,
        extra_headers: Mapping[str, str],
        audio: rtc.AudioFrame | None = None,
    ) -> DecisionResponse:
        started = time.perf_counter()
        names = list(decisions)
        errors = {n: "unsupported decision kind" for n in names
                  if not isinstance(decisions[n], Probability)}  # fmt: skip
        asked = [n for n in names if n not in errors]
        listing = "\n".join(f"{i}. {decisions[n].prompt}" for i, n in enumerate(asked, 1))
        r = await self._client.post(
            self._url,
            json={
                "model": self._model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": f"<text>\n{input}\n</text>\n\n{listing}"},
                ],
                **self._extra,
            },
        )
        if r.status_code != 200:
            raise APIStatusError(
                f"decision error: {r.text[:200]}",
                status_code=r.status_code,
                retryable=r.status_code >= 500 or r.status_code == 429,
            )
        body = r.json()
        results: dict[str, Any] = {}
        try:
            answer = json.loads(body["choices"][0]["message"]["content"])
            for i, n in enumerate(asked, 1):
                results[n] = ProbabilityResult(value=min(max(float(answer[str(i)]), 0.0), 1.0))
        except (ValueError, KeyError, TypeError, IndexError) as e:
            errors.update({n: f"{type(e).__name__}: {e}" for n in asked if n not in results})
        usage = body.get("usage") or {}
        return DecisionResponse(
            results=results,
            errors=errors,
            request_id=body.get("id") or f"structured-{int(started * 1000)}",
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )

    async def aclose(self) -> None:
        await self._client.aclose()
