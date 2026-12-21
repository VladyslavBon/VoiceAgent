# Architecture decisions

What was decided, why, and what it costs. The numbers come from measurements in this
repository: evals, benchmarks and load tests.

## 1. LiveKit Agents as the foundation, built-ins first
**Decision.** The voice side is a LiveKit Agents worker (`AgentServer`, explicit
dispatch). Custom code is written only where the framework offers nothing. Built-ins in
use: `FallbackAdapter`, `EndCallTool`, `GetNameTask` / `GetPhoneNumberTask`,
`DecisionGuardrail`, `AgentSession.run()` for evals, `tts_text_transforms`, OpenTelemetry
tracing, Prometheus metrics.

**Why.** Turn-taking, interruptions and provider retries are the hardest parts of a voice
agent, and they are expensive to get right from scratch.

**Cost.** Some behaviour is only visible in the framework's source:
- `session.run()` does not call `on_user_turn_completed`, so retrieval lives in `llm_node`;
- in dev mode `num_idle_processes=0` breaks two concurrent calls;
- a job lives ~18 s after the caller hangs up.

## 2. End of turn: audio turn detector plus dynamic delays
**Decision.** The `tuned` profile:
- the LiveKit turn detector model, run locally;
- a dynamic endpointing delay of 0.3–2.5 s;
- an interruption counts only after ≥0.6 s and ≥2 words;
- preemptive generation.

**Why.** VAD alone cuts the caller off at a mid-sentence pause, and a text end-of-utterance
model waits for STT and adds latency. On a "mhm" during the agent's reply, `tuned`
interrupted 0 times out of 2; the other profiles interrupted 2 out of 2.

**Cost.** A 1.2 s pause mid-sentence still cuts the caller off in every profile. Unsolved.

## 3. Facts in the prompt, policies in RAG, retrieval before every reply
**Decision.** Prices, opening hours and a 14-day calendar with dates are rendered into the
system prompt from the scenario. All other knowledge (policies, parking, preparation,
aftercare) lives in the knowledge base and is retrieved in `llm_node` before every reply
to a caller turn. The `search_knowledge` tool stays for follow-up lookups.

**Why.** Models are bad at date arithmetic ("next Monday") and must never guess prices. A
small model often skipped the search tool and answered "I don't know" (evals: 0/10).

**Cost.** Every caller turn pays for one embedding and one rerank call (~0.65 s p50).

## 4. pgvector in the same Postgres, two-stage retrieval
**Decision.** `vector(768)` with HNSW and `tsvector` with GIN in one table. The first stage
gathers candidates from vector search (OpenAI text-embedding-3-small via OpenRouter, 768
dimensions)
and full-text search. The second stage, a cross-encoder reranker (Voyage
rerank-2.5-lite via OpenRouter), orders them and drops clearly off-domain passages. If
the reranker fails, retrieval falls back to vector order with a distance threshold.

**Why.** One database gives shared transactions, backups and tenant isolation. In the
benchmark, RRF fusion with full-text ranked worse than pure vector search on paraphrased
questions, while the reranker lifted hit@1 from 0.88 to 1.0. Against Qdrant on 50k
vectors, both returned the same results; Qdrant was faster, but not enough to justify a
second datastore at this scale.

**Cost.** No score threshold cleanly separates "the knowledge base has no answer": the
weakest correct passage can score 0.39 and an unanswerable question 0.51. That decision
stays with the LLM.

## 5. Guardrails: a decision model for caller turns, rules for agent sentences
**Decision.** LiveKit's `DecisionGuardrail`:
- caller turns go to Gemini's `DecisionModel` (prompt injection, abuse, wants a human),
  with `StructuredDecisionModel` (gpt-oss, probabilities as JSON) as the fallback;
- every agent sentence is checked by deterministic rules: no money amount that is
  neither a scenario price nor in a passage retrieved during this call, and no leaked
  prompt or tool names.

**Why.** On 28 labeled decisions, the Gemini decision model was right 28 times at
~255 ms, versus 27 at ~340 ms for gpt-oss-120b. Rules cost 0 ms and are deterministic,
which matters for a check that runs on every sentence.

**Cost.** Rules are strict: a sum the model computes itself ("35 + 10 = 45") is blocked.
The free Gemini tier is capped at 500 requests per day, which is why the fallback exists.

## 6. Decision API: structured output, but the database is the source of truth
**Decision.** After the call an LLM returns a `CallOutcome` (Pydantic via
`response_format`, one repair attempt), and `reconcile()` checks it against the
database. On a mismatch it sets `needs_human` and lowers the confidence.

**Why.** An LLM can "confirm" a booking that does not exist. This was caught live.

**Cost.** Every field that exists in the database has to be reconciled.

## 7. Capacity and spend limits
**Decision.**
- Tenant slots: an atomic Lua script in Redis; an extra call gets 429 before a room exists.
- Worker slots: `load_fnc` = active calls / limit; `drain_timeout` so a deploy does not
  cut calls.
- A daily spend budget per tenant: new calls get 429 once `calls.cost_usd` since local
  midnight reaches it.
- An output token cap per LLM request.

**Why.** One tenant must not take all the capacity or money, and a worker must not
accept more calls than it can serve. The output cap exists because gpt-oss once
generated 39,726 tokens of "......" in a single eval case, a third of the suite's cost.

**Cost.** The real ceiling is provider rate limits; the budget counts list prices, not
the actual invoice.

## 8. Cloud providers with fallbacks, chosen per call
**Decision.**
- LLM: OpenRouter `gpt-oss-120b` pinned to Groq and Cerebras → Groq → Gemini, through
  `FallbackAdapter`. The chain can be overridden per call.
- STT: Deepgram Nova-3 (streaming) → Groq Whisper.
- TTS: Piper, locally on the CPU.
- No local LLMs: a local model was measured and dropped, because the cloud chain beat it
  on quality and latency.

**Why.** Real failover at low cost. A rejected key fails over immediately; a hung
provider costs one ~3 s timeout, and later requests go straight to the fallback.

**Cost.** Free-tier quotas still apply to the fallbacks (Groq: 100 requests per day per
model, Gemini: 500).

## 9. Privacy by default
**Decision.**
- No call audio is recorded.
- Phones, emails and card numbers are masked in transcripts and in every log line.
- Transcripts are deleted after 30 days, callback contacts after 90.
- The real phone number is stored only on the booking.
- Knowledge base documents are screened for prompt injection at ingest; flagged chunks
  are quarantined.

**Why.** Transcripts are the most sensitive data stored, and tenants write the knowledge
base, which makes it a path for indirect prompt injection.

**Cost.** Names cannot be masked with regular expressions, so they stay in transcripts.

## 10. Security: fail closed, encrypt what identifies people, limit what costs money
**Decision.**
- One admin bearer token for everything except health, the call page and
  `POST /web-calls`; with no token configured those endpoints return 503.
- Phone numbers encrypted at the application level (Fernet, rotatable keys).
- Per-IP limit on the public call endpoint on top of tenant slots and daily budgets.
- CSP without inline scripts on the two HTML pages; gitleaks, pip-audit and bandit
  rules in CI.

**Why.** A forgotten setting must not expose transcripts. A database dump is the most
likely leak, and phones are the identifying data that is not needed in clear outside
the app. The public endpoint spends real money per request.

**Cost.** Phones cannot be searched by value. One shared token has no per-tenant scope or
audit trail. The full analysis and accepted risks are in [threat-model.md](threat-model.md).
