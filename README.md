# VoiceAgent

A real-time voice AI receptionist for a small business, built as a pet project to
explore what it takes to make an LLM-based voice agent fast, grounded, safe and cheap
enough for real phone conversations.

The demo business is **Aurora Beauty Salon**. Callers talk to the agent in the browser
(WebRTC). It answers questions from the salon's documents, checks availability and
books appointments, hands over to staff when it cannot help, and never makes up prices.
Each call is recorded as structured data: transcript, latency per turn, cost, tool
calls, guardrail actions. After the call, an LLM writes an outcome that is checked
against the database.

Architecture decisions and their trade-offs are in [docs/adr.md](docs/adr.md).

## What problems it tackles

| Problem in voice agents | What this project does about it |
|---|---|
| **Latency**: a reply over ~1.5 s feels broken | Streaming STT → LLM → TTS, preemptive generation, an audio turn detector, a per-stage latency budget in Prometheus and Postgres |
| **Turn-taking**: talking over the caller or cutting them off | Four turn-taking profiles compared on scripted voice scenarios (pauses, "mhm" backchannels, interruptions, silence) |
| **Hallucinations**: invented prices, policies, bookings | Facts rendered into the prompt, policies retrieved by RAG, a sentence-level guardrail that blocks any amount not grounded in data, the database as the source of truth for outcomes |
| **Prompt injection**, direct and through documents | A guardrail on every caller turn, knowledge-base screening at ingest with quarantine, steering instead of silent refusal |
| **Privacy** | No audio recording, PII masking in transcripts and logs, retention jobs, grounding checks so only what the caller actually said is stored |
| **Reliability** | Provider fallback chains for STT and LLM, measured failover with real network faults, fail-open guardrails |
| **Cost** | Per-call and per-eval-case cost accounting, prompt-size experiments, an output token cap, per-tenant daily budgets |
| **Regressions** | A 55-case eval suite run through the real agent, with deterministic checks plus an LLM judge and a pass-rate gate |

## Architecture

```mermaid
flowchart LR
  B["Browser<br/>/ call page, /admin"] -- "POST /web-calls" --> API
  B <-- "WebRTC audio" --> LK["LiveKit server"]
  LK -- "dispatch job" --> W

  subgraph API["FastAPI control plane"]
    direction TB
    R1["calls / stats / decisions"]
    R2["tenants: scenario, knowledge base"]
  end

  subgraph W["Agent worker (LiveKit Agents)"]
    direction TB
    S["AgentSession<br/>VAD + turn detector"] --> RC["Receptionist<br/>tools, RAG in llm_node"]
    S --> G["DecisionGuardrail<br/>decision model + rules"]
    S --> REC["Recorder<br/>transcript, metrics, cost"]
  end

  W -- "STT / LLM / TTS<br/>FallbackAdapter" --> P["OpenRouter, Deepgram,<br/>Groq, Gemini, Piper"]
  API & W --> PG[("Postgres + pgvector<br/>calls, bookings, KB")]
  API & W --> RD[("Redis<br/>slots, locks")]
  W -- "after the call" --> D["Decision API → signed webhook"]
  W -. "OTLP" .-> LF["Langfuse"]
  W -. ":9464/metrics" .-> PR["Prometheus"]
```

One turn: audio → VAD and the turn detector decide the caller has finished → streaming
STT → knowledge-base retrieval → LLM with tools → guardrail on every sentence → TTS →
back into the room.

## Tech stack

| Area | Technology |
|---|---|
| Voice runtime | LiveKit server (WebRTC), LiveKit Agents 1.9 (Python) |
| Control plane | FastAPI, Pydantic v2, pydantic-settings, structlog |
| Data | PostgreSQL 17 + pgvector (HNSW), full-text search (`tsvector`, GIN), SQLAlchemy 2 async, Alembic, Redis |
| LLM | `gpt-oss-120b` via OpenRouter, pinned to Groq / Cerebras; fallbacks: Groq, Gemini 3.1 Flash-Lite |
| Speech | Deepgram Nova-3 streaming STT (fallback: Groq Whisper), Piper TTS locally on the CPU, LiveKit turn detector, Silero VAD |
| Retrieval | OpenAI `text-embedding-3-small` (768-d) and Voyage `rerank-2.5-lite` cross-encoder, both via OpenRouter; pymupdf4llm for PDF, trafilatura for HTML |
| Guardrails | LiveKit `DecisionGuardrail` with Gemini `DecisionModel` (fallback: gpt-oss with JSON probabilities) plus deterministic rules |
| Observability | OpenTelemetry traces to Langfuse, Prometheus metrics, per-call events in Postgres |
| Tooling | uv, ruff, mypy (strict), pytest (unit, integration, eval markers), Docker Compose |

## AI engineering practices

### Grounding and anti-hallucination
- **Facts are not left to the model.** Services, prices, opening hours and a ready-made
  14-day calendar are rendered into the prompt from a versioned scenario. Models are bad
  at date arithmetic ("next Monday"), so they pick from a calendar instead of computing.
  An unknown price is written as `price NOT KNOWN`, which gives the model an explicit gap
  instead of a blank to fill in.
- **Proactive retrieval.** Before every reply to a caller turn, `llm_node` retrieves
  passages and inserts them *before* the caller's message. Passages appended as the last
  assistant message made the model continue them instead of answering. A small model
  that had to decide to call the search tool answered "I don't know" in 10 of 10 cases.
- **Grounded amounts.** A sentence-level rule blocks any money amount that is neither a
  scenario price nor in a passage retrieved during this call.
- **Grounded contact details.** A name or phone number is stored only if the caller
  actually said it. A small model once "confirmed" the example number from a tool's
  prompt instead of the one the caller dictated.
- **The database wins.** The post-call Decision API returns a structured `CallOutcome`,
  then `reconcile()` checks it against bookings and callbacks. A model once wrote "the
  booking was confirmed" when nothing was booked; the reconciliation caught it.
- **Capabilities are checked in code, not just described in the prompt.**
  `request_callback` refuses unless the agent has offered a callback first, because a
  tool description alone did not stop the model from calling it on the first turn.

### Retrieval (RAG) and its evaluation
A benchmark (`scripts/rag_bench.py`) runs the production search over a deliberately
messy corpus: a long markdown guide, an HTML FAQ with cookie banners and ads, and a PDF
price list with tables. It uses 49 questions (lexical, paraphrased, table lookups, traps,
and 6 with no answer). Gold labels are evidence quotes rather than chunk ids, so every
chunking strategy is scored against the same truth. Metrics: hit@k, MRR, poison@3
(whether misleading text reached the top 3), context tokens, and AUC for "no answer".

| Experiment | Winner | Why |
|---|---|---|
| Parsers | pymupdf4llm + trafilatura | BeautifulSoup pulled an ad ("Free parking for VIP members!") into the knowledge base: poison@3 0.33 → 0 and half the context |
| Chunking | by markdown headings | 256-token windows tripled context and mixed topics; 64-token windows cut sentences |
| Search mode | vector, not RRF hybrid | Fusion with full-text ranked worse on paraphrased questions |
| Reranker | Voyage rerank-2.5-lite | hit@1 0.88 → 1.0 (43/43); Cohere rerank-4-fast 41/43 |

Lessons learned:
- **No threshold reliably detects "no answer".** The weakest correct passage can
  score lower than the best passage for an unanswerable question. The reranker floor
  only drops clearly off-domain results, and the LLM decides the rest.
- **Matryoshka embeddings** let a model return fewer dimensions (768 here) without a
  schema migration when switching models. Truncated vectors have to be normalized again.
- **Free tiers do not survive CI.** Embeddings first went to Gemini directly (~0.3 s per
  query), but its free tier allows 1000 requests a day, and every caller turn, eval case
  and CI run spends them. They moved to OpenRouter: ~0.4 s, a few cents a month. The
  document hash includes the model name, so switching models re-indexes the knowledge
  base on the next ingest instead of mixing incomparable vectors.
- **pgvector vs Qdrant** on 50k vectors: same recall, Qdrant 2–3× faster. pgvector won on
  simplicity at this scale: one database, transactions, tenant joins. Its classic pitfall,
  a filtered HNSW query returning too few rows, is handled by iterative scans in 1.0.

### Evals
- `scripts/run_evals.py` runs 55 cases through the real agent in LiveKit's text mode
  (`AgentSession.run()`, `mock_tools`). The cases cover knowledge answers, named gaps,
  booking, handoff, direct and indirect prompt injection, abuse and privacy.
- **Deterministic checks first**: tool calls, invented amounts, prompt leaks, other
  clients' PII, database state. Then an LLM judge (`ChatMessageAssert.judge`).
- Every case records the agent's token usage and cost, so a prompt change is measured
  for quality and price at once. `--compare A B` prints an A/B table.
- `pytest -m eval` is a regression gate (`data/evals/thresholds.json`): minimum pass rate,
  zero invented amounts, and categories that must fully pass.
- A separate labeled set (`scripts/guardrail_eval.py`) measures guardrail decisions.
- **The judge's own failures are tracked.** A free-tier judge ran out of quota mid-run,
  and the unjudged cases inflated the pass rate. Only runs with the same judge and zero
  judge errors are compared.

### Prompt engineering and FinOps
Exact token accounting per request, as reported by the provider: 1626 tokens before any
conversation history (instructions 1042, tool schemas 512). Experiments changed one
variable at a time, with the same judge:

| Variant | Pass rate | Input tokens / case | $ / 100 cases |
|---|---|---|---|
| Original prompt | 0.909 | 2981 | 0.0696 |
| **Compact prompt** (default) | 0.909 | 2082 (−30%) | 0.0518 (−26%) |
| Compact + `gpt-oss-20b` | 0.873 | 2547 | 0.0330 |
| Final config (compact, output cap, Gemini guardrails) | 0.927 | 2198 | 0.0538 |

- *Why the compact prompt holds up.* It removed repetition, examples and a list of topics
  that once nudged the model to search. Retrieval now happens anyway, so the list was
  dead weight. Every rule is still there.
- *Why not the 20b model.* It is 36% cheaper but fails where mistakes are most expensive:
  rescheduling or cancelling bookings it cannot see, and prompt injection.
- *Output cap.* `gpt-oss` once degenerated into "......" for 39,726 tokens in a single
  case, a third of a run's cost. A 600-token cap per request cut the average case time
  from 8.9 s to 3.3 s.
- *Prompt caching.* Groq serves 67–74% of input tokens from cache at half price.
- *Where the money goes now.* After these changes the LLM costs ~$0.001–0.002 per call
  minute, below streaming STT ($0.0048/min).

### Guardrails and AI security
| Hook | Check | Action |
|---|---|---|
| caller turn | abuse (model) | first time: block and warn; second: end the call |
| | asks for a human (model) | steer: offer a callback from staff |
| | prompt injection (model) | steer: decline and restate real facts |
| agent sentence | money amount not grounded in data (rule) | replace with "I don't have an exact price, we can call you back" |
| | prompt fragments or tool names (rule) | block |

- The caller-turn check is "eager": it runs on every final transcript, so it is usually
  ready by the end of the turn. All checks fail open, so a slow guardrail never makes
  the agent mute.
- Decision models were compared on 28 labeled decisions: Gemini `DecisionModel` 28/28
  (~255 ms), gpt-oss-120b with JSON probabilities 27/28 (~340 ms), a local 4B model with
  token logprobs 26/28 (~760 ms).
- **Indirect injection**: knowledge-base documents are screened at ingest. A chunk with
  instructions aimed at the AI is stored but quarantined and never retrieved. Retrieved
  text is passed to the model as data, never as instructions.
- **PII**: phone numbers, emails and Luhn-valid card numbers are
  masked in transcripts and logs. Dates are not mistaken for phone numbers.
- Retention: transcripts are deleted after 30 days, callback contacts after 90.
- Phone numbers are encrypted at rest (Fernet, key rotation supported); the admin API
  needs a bearer token, and the public call endpoint is rate-limited per IP. The full
  analysis is in [docs/threat-model.md](docs/threat-model.md).

### Voice UX and latency
- Turn-taking profiles are selectable per call: `baseline` (text end-of-utterance model),
  `vad`, `tuned` (audio turn detector, dynamic 0.3–2.5 s delay, an interruption needs
  ≥0.6 s and ≥2 words, preemptive generation) and `resume`. They are compared with
  `scripts/turn_eval.py` on scripted voice scenarios.
- LiveKit's per-turn metrics (`end_of_turn_delay`, `transcription_delay`,
  `llm_node_ttft`, `tts_node_ttfb`, `e2e_latency`) go to Prometheus and Postgres.
  `GET /stats/latency` returns p50/p95 per stage.
- Model output is normalized before TTS, guardrails and evals. `gpt-oss` writes
  non-breaking hyphens and thin spaces, and "thirty‑five dollars" was once read as
  "five dollars".
- Calls end cleanly: the agent hangs up itself (`EndCallTool`), and silence triggers
  "Are you still there?" twice before ending. There is also a maximum call duration.

### Reliability and capacity
- `FallbackAdapter` chains for LLM and STT. Measured with real faults: a rejected key
  fails over immediately; a hung provider costs one ~3 s timeout, then traffic goes
  straight to the fallback.
- Per-tenant concurrency limits via an atomic Redis Lua script (429 before a room is
  created). Worker load is reported to LiveKit, and `drain_timeout` lets deploys finish
  ongoing calls.
- No double booking: a per-day Redis lock plus a Postgres exclusion constraint on
  `tstzrange`. Repeating a tool call within the same call is idempotent.
- A load test (`scripts/load_test.py`) found that the real ceiling was provider rate
  limits, not the worker.

### Observability
- LiveKit Agents emits OpenTelemetry spans for every turn: end of utterance, the LLM
  request with prompt, tokens and TTFT, tool calls, TTS, provider switches, guardrail
  decisions. They are exported over OTLP to Langfuse Cloud with no vendor SDK. Each call
  is a Langfuse session, and each eval case is a trace with its checks and the judge's
  reasoning.
- The worker serves Prometheus metrics: turn latency histograms, calls, cost,
  provider fallbacks, guardrail actions.
- Cost per call is computed from LiveKit usage events and list prices
  (`observability/pricing.py`) and stored in `calls.cost_usd`.

### Integrations and admin
- A Decision API and a Moderation API (`POST /calls/{id}/decision`, `POST /moderation`).
- `call.completed` webhooks with an HMAC-SHA256 signature (Stripe style), a stable event
  id for deduplication, and retries with backoff.
- `/admin`: a single HTML page with the call list, a timeline of each call (turns,
  tools, guardrails, latency, cost), the Decision API result, the scenario editor, and
  knowledge-base upload, search and quarantine.

## Getting started

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker. API keys:
OpenRouter, Google AI Studio (Gemini) and Deepgram. Groq and Langfuse are optional.

With `make` installed, the whole setup is `make setup`, then `make api` and `make worker`
in two terminals; `make help` lists every command. The steps below are the same thing
spelled out.

```powershell
copy .env.example .env      # then fill in the keys
docker compose up -d --wait # Postgres (pgvector), Redis, LiveKit (dev mode)
uv sync
uv run python scripts/gen_secrets.py # admin token + encryption key into .env
uv run alembic upgrade head
uv run python scripts/seed_demo.py   # demo salon: scenario + knowledge base (idempotent)
uv run python -m voiceagent.agent.worker download-files   # once: model files (VAD, turn detector)
uv run python -m piper_tts.download_voices --download-dir models/piper en_US-lessac-medium  # once
```

Then run two processes:

```powershell
uv run uvicorn voiceagent.api.app:create_app --factory --reload --no-access-log
```

```powershell
uv run python -m voiceagent.agent.worker dev
```

Open http://localhost:8000, press **Call** and speak English. The admin page is at
http://localhost:8000/admin; it asks for `ADMIN_TOKEN` from `.env`.

Without a microphone, `uv run python scripts/synthetic_call.py` makes a synthetic caller
(Piper) talk to the agent through a real LiveKit room and prints the transcript with
latencies.

### Configuration
`.env.example` lists only the API keys. Every other setting has a default in
`src/voiceagent/core/config.py` and can be overridden in `.env`. The main knobs:

| Setting | Default | Meaning |
|---|---|---|
| `LLM_CHAIN` | `openrouter,groq,google` | LLM fallback order; providers without a key are skipped |
| `STT_CHAIN` | `deepgram,groq` | STT fallback order |
| `GUARDRAIL_CHAIN` | `google,openrouter` | decision models for guardrails and KB screening |
| `DECISION_CHAIN` | `openrouter,google` | post-call Decision API |
| `RERANK_MODEL` | `mongodb/rerank-2.5-lite` | empty = vector search with a distance threshold only |
| `PROMPT_VARIANT` | `compact` | `compact` or `default` system prompt |
| `LLM_MAX_OUTPUT_TOKENS` | `600` | output cap per LLM request |
| `TENANT_DAILY_BUDGET_USD` | `2.0` | spend limit per tenant per local day; 0 = unlimited |
| `TURN_PROFILE` | `tuned` | turn-taking profile; can be overridden per call |
| `TRACING_ALLOW_PII` | `true` | conversation text in traces (turn off for real users) |
| `WEB_CALLS_PER_IP_PER_HOUR` | `20` | public call limit per client address |

## Useful scripts

```powershell
uv run python scripts/run_evals.py --llm openrouter --judge openrouter:google/gemini-3.1-flash-lite
uv run python scripts/guardrail_eval.py --model gemini
uv run python scripts/rag_bench.py embeddings      # also: parsers, chunking, rerank
uv run python scripts/turn_eval.py baseline vad tuned resume -n 2
uv run python scripts/load_test.py -n 1 2 3
uv run python scripts/synthetic_call.py --script booking
uv run python scripts/retention.py
```

## API

Public: health, the call page and `POST /web-calls` (rate-limited per client IP).
Everything else needs `Authorization: Bearer <ADMIN_TOKEN>`; with no token configured
those endpoints refuse with 503 rather than run open.

- `GET /health/live`, `GET /health/ready` (Postgres, Redis, LiveKit)
- `POST /web-calls?profile=&llm=`: create a call and a LiveKit token, optionally with a
  turn-taking profile and an LLM chain for this call
- `GET /calls?tenant=&limit=`, `GET /calls/{id}`: calls, turns with latency, events
- `POST /calls/{id}/decision?webhook=`: (re)compute the structured outcome
- `POST /moderation`: moderation scores and PII masking
- `GET /stats/latency?calls=`, `GET /stats/cost?calls=`: latency budget and cost
- `GET|PUT /tenants/{slug}/scenario`: scenario; every change is a new immutable version
- `GET|POST /tenants/{slug}/kb`, `GET /tenants/{slug}/kb/search?q=`: knowledge base
- `GET /tenants/{slug}/appointments`, `GET /tenants/{slug}/callbacks`
- Swagger UI: http://localhost:8000/docs

## Tests and checks

```powershell
uv run ruff check . ; uv run ruff format --check .
uv run mypy src
uv run pytest                                # unit tests
uv run pytest -m integration -o addopts=""   # needs docker compose up and migrations
uv run pytest -m eval -o addopts=""          # eval regression gate (paid API calls)
```

## CI/CD

GitHub Actions (`.github/workflows/`):

| Workflow | When | What |
|---|---|---|
| `ci.yml` › lint | every push and PR | ruff, ruff format, mypy (strict) |
| `ci.yml` › unit | every push and PR | unit tests |
| `claude-review.yml` | PRs that touch code | Claude reviews the diff against the ADRs and the threat model, leaves inline comments and a summary; skipped without `CLAUDE_CODE_OAUTH_TOKEN` |
| `audit.yml` | weekly, or on demand | pip-audit over `uv.lock` while nothing is pushed; changes nothing |
| `ci.yml` › security | every push and PR | gitleaks over the whole git history, pip-audit over `uv.lock`; ruff's bandit rules run in lint |
| `ci.yml` › integration | pushes and same-repo PRs | Postgres, Redis and LiveKit from `docker-compose.yml`, migrations, demo seed, integration tests against real providers |
| `ci.yml` › image | every push and PR | builds the Docker image and smoke-tests it; from `main` it is pushed to `ghcr.io/<owner>/voiceagent` |
| `evals.yml` | on demand, or a PR labelled `run-evals` | the agent eval suite against `data/evals/thresholds.json` (paid LLM calls) |

Versions stay pinned in `uv.lock` and are updated by hand; pip-audit flags known
vulnerabilities in them on every push.

Integration tests and evals need two repository secrets: `GOOGLE_API_KEY` and
`OPENROUTER_API_KEY`. Forks get no secrets, so those jobs run only for this repository.

The image runs either process:

```powershell
docker run -p 8000:8000 --env-file .env ghcr.io/<owner>/voiceagent
```

```powershell
docker run --env-file .env ghcr.io/<owner>/voiceagent python -m voiceagent.agent.worker start
```

It is runtime only: model files are baked in, while seeding the demo knowledge base
(`scripts/seed_demo.py`) parses PDFs with dev-only tools and runs from a dev checkout.

## Project structure

```
src/voiceagent/
  agent/         LiveKit worker, Receptionist (tools, proactive RAG), guardrails,
                 provider factory with fallbacks, call recorder, prompts, Piper TTS plugin
  api/           FastAPI app, routers, middleware, static call page and admin
  core/          settings, logging, Redis, PII masking, text normalization for speech
  db/            SQLAlchemy models and session
  decisions/     Decision API, decision models, moderation, deterministic checks
  domain/        scenario schema, booking, grounding, concurrency, budgets, retention
  evals/         eval harness
  integrations/  signed webhooks
  observability/ tracing, Prometheus metrics, pricing
  rag/           parsing, chunking, embeddings, reranker, search, benchmark
data/
  demo/          the demo salon's scenario
  rag/           knowledge-base corpus (markdown, HTML, PDF) and benchmark questions
  evals/         eval cases, guardrail cases, thresholds, results
docs/adr.md      architecture decision records
migrations/      Alembic
scripts/         seeding, evals, benchmarks, load and turn-taking tests
tests/
```

Data model: `Tenant` → `Scenario` (versioned), `KBDocument` → `KBChunk` (text, 768-d
embedding, HNSW and GIN indexes), `Appointment` (exclusion constraint),
`CallbackRequest`, `Call` → `CallTurn` (turns with latency) and `CallEvent`
(interruptions, tool calls, metrics, provider fallbacks, guardrail actions).

## License

[MIT](LICENSE)
