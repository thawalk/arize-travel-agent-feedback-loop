# AI Travel Agent

A simple AI travel agent built on the Anthropic API. It helps users plan trips: searching flights and hotels, checking the weather, and assembling day-by-day itineraries. All travel data comes from local JSON fixtures in `data/` — there are no external API calls beyond the LLM.

It exposes two interfaces:

- an interactive **CLI chat** (`python -m agent.chat`)
- a **FastAPI endpoint** (`POST /chat`) with in-memory multi-turn conversations

## How it works

The agent is a standard Anthropic tool-calling loop, written plainly with no frameworks:

```
agent/
├── config.py   # env vars (model, data dir)
├── prompt.py   # system prompt
├── tools.py    # tool schemas + implementations backed by data/*.json
├── loop.py     # the tool-calling loop
├── chat.py     # CLI entrypoint
└── api.py      # FastAPI app
data/
├── flights.json
├── hotels.json
└── weather.json
scripts/
└── generate_traffic.py   # sends ~20 sample queries to the API
```

The model can call four tools:

| Tool | What it does |
|---|---|
| `search_flights(origin, destination, date)` | Look up flights between two cities |
| `search_hotels(city, check_in, check_out)` | Look up hotels for a stay |
| `get_weather(city, date)` | Get a forecast for a city |
| `create_itinerary(destination, num_days, notes?)` | Assemble a day-by-day trip plan |

## Setup

Requires Python 3.11+ and an Anthropic API key.

With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv sync
```

Or with pip:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Then configure your key:

```bash
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY
```

Environment variables:

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | yes | — | Anthropic API key |
| `ANTHROPIC_MODEL` | no | `claude-haiku-4-5` | Model used by the agent |

## Usage

### CLI chat

```bash
uv run python -m agent.chat
```

```
you> Find me a flight from New York to Miami on March 12, 2026.
agent> I found a few options for you! ...
```

Type `quit` (or Ctrl-D) to exit. Conversation history is kept for the session.

### API

Start the server:

```bash
uv run uvicorn agent.api:app
```

Send a message:

```bash
curl -s localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "I need a hotel in Paris from June 10 to June 14, 2026."}'
```

```json
{"reply": "Here are some hotels in Paris for those dates! ...", "conversation_id": "1f0e..."}
```

To continue a conversation, pass the returned `conversation_id` back:

```bash
curl -s localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "Which one is cheapest?", "conversation_id": "1f0e..."}'
```

Conversations are held in memory and reset when the server restarts. `GET /health` returns `{"status": "ok"}`.

### Traffic generator

With the API server running, send ~20 varied sample queries (including one multi-turn conversation):

```bash
uv run python scripts/generate_traffic.py
```

Point it at a different host with an argument or env var:

```bash
uv run python scripts/generate_traffic.py http://localhost:9000
# or
TRAVEL_AGENT_URL=http://localhost:9000 uv run python scripts/generate_traffic.py
```

## Notes

- Flight, hotel, and weather data are static fixtures — edit the files in `data/` to change what the agent can find.
- There is no database, auth, or persistence; this is intentionally a minimal service.

## Feedback-loop foundation

This repo is a private fork of `Arize-ai/sample-travel-agent` at `0080b11`.
The `upstream` remote fetches from Arize and has its push URL disabled, `origin` is the private working repo.
Everything under `agent/`, `data/` and `scripts/generate_traffic.py` is unchanged from upstream, so the starter's defects can be reproduced before anything is fixed.
The model comes from `ANTHROPIC_MODEL`, defaulting to `claude-haiku-4-5` (`agent/config.py:8`).

Fast checks, all offline with no keys and no model calls:

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest -q
uv run python scripts/trace_probe.py
```

`scripts/trace_probe.py` emits one synthetic agent turn as OpenInference spans (AGENT root with LLM and TOOL children sharing a `session.id`) into an in-memory exporter.
Its attributes are constants with no user content.
The tests pin the four tool schemas, the traffic generator inventory (22 conversations, 23 messages) and the default model.
They disable `load_dotenv` so no `.env` is ever read.

### Live export to Arize AX (opt-in, trace-only)

`--live` sends the same synthetic spans through the official `arize.otel.register`, which reads `ARIZE_SPACE_ID` (the base64 space ID, not its name) and `ARIZE_API_KEY` from the process environment.
It exports over OTLP/HTTP to `Endpoint.ARIZE` by default (`--transport grpc` keeps the SDK's gRPC option), because gRPC fails behind TLS-intercepting proxies here.
TLS verification stays on, so the CA bundle the exporter uses must trust the certificate chain it sees.
The SDK flush only drains its queue and does not report whether Arize accepted the spans, so the probe never claims delivery.
It prints the new `trace_id` and root `span_id`, then exits 3, meaning "sent, delivery unverified".
Delivery counts as verified only after reading back that trace with the `ax` CLI and finding exactly 3 spans (AGENT, LLM, TOOL) with `session.id=probe-session-0001`.

| Exit | Meaning |
|---|---|
| 0 | offline probe ok |
| 1 | flush timed out |
| 2 | `ARIZE_SPACE_ID` or `ARIZE_API_KEY` not set |
| 3 | sent, delivery unverified until `ax` readback |

Run this in your own terminal (zsh), from the repo root.
Environment variables do not reach shells or agents that are already running, so the probe and the readback must run in the same terminal.
`read -s` keeps the key off the screen and out of shell history, and later commands reference only `$ARIZE_API_KEY`, never the value.

```zsh
read -rs "ARIZE_API_KEY?Arize API key (hidden): "; echo
read -r "ARIZE_SPACE_ID?Arize space ID: "
export ARIZE_API_KEY ARIZE_SPACE_ID

uv run python scripts/trace_probe.py --live --project travel-agent-probe; echo "exit=$?"
# expect exit=3 and a trace_id=... line

# One-time CLI profile (ax-profiles.md:50). It stores the key in ax's own config,
# so later readbacks work without the env var.
ax profiles create --api-key "$ARIZE_API_KEY"
ax profiles validate

ax spans export travel-agent-probe --space "$ARIZE_SPACE_ID" --trace-id <trace_id> --stdout
```

`ax profiles create --auth-method oauth` followed by `ax auth login` is the keyless option for the CLI alone, but the SDK export still needs `ARIZE_API_KEY`.
The readback prints only the synthetic spans, so its span count, kinds and session id are safe to share.
Never paste the key itself anywhere.

This is a trace-shape probe only and does not show that the AX features the plan depends on work.
Logging eval scores uses `ArizeClient(...).spans.update_evaluations(space_id=..., project_name=..., dataframe=...)` with `eval.<name>.label`, `eval.<name>.score`, `eval.<name>.explanation` and `context.span_id` columns (Arize online evals docs, archived at `archive/05_platform_docs/ax_online_evals.md:143-163`), which is not built yet.
Real agent traffic is not instrumented yet, because spans must be scrubbed of PII before they reach any observability tool.

## Offline safety primitives

`feedback_loop/` holds the zero-key building blocks for the first critical slice.
They need no API key, make no model calls and touch no cloud service.
Importing the package sets `PYTHON_DOTENV_DISABLED=1`, so `agent/config.py` never reads a `.env`.
The runtime is Python 3.12 (`.python-version`) with Presidio 2.2.366, spaCy 3.8.18 and `en_core_web_lg` 3.8.0 pinned by URL and hash in `uv.lock`.

### Independent oracle

`feedback_loop/oracle.py` reads `data/*.json` itself and never imports any `agent` code, so the trusted grader cannot pick up candidate code.
Hotels are valid for the whole stay when the last night (`check_out - 1 day`) is on or before `available_to` (plan D6 convention).
Flights match origin and destination in that direction, with no date argument because the fixtures have none.
Invalid input raises `ValueError`, and no inventory is an honest empty list.
`evals/v1_cases.json` holds the 13 D6 cases (14 turns, 7 dev and 6 held-out), with generator turns verbatim from `scripts/generate_traffic.py`.

```bash
uv run python -m feedback_loop.oracle
```

It prints fixture SHA-256 hashes, checks all 13 cases against their expected truth, and then checks the two recorded `tool_reproducer` cases.
Those are frozen in `evals/v1_tool_reproducers.json` with the upstream commit and source hashes: for G16 the base `search_hotels` also returned Le Marais Boutique, and for G10 the base `search_flights` returned the reverse-direction NH 105.
They are direct tool calls, not agent failures, and tests use only the records, so a correct repair of the tools breaks nothing.
`uv run python scripts/tool_repro.py` calls the current tools on the same requests and reports whether they still match the recorded baseline, as a diagnostic rather than a test.

### Privacy boundary

`feedback_loop/privacy.py` implements the D7 policy.
`process_turn(turn)` returns `SafeTurn(status, payload, flags)`, and `sanitise_payload(payload)` covers any other outbound payload, such as an email, raising `PrivacyError` on failure.
Anything bound for spans, SQLite, logs, files, email or PR bodies must go through one of them first.

- Masked classes are replaced with `<ENTITY_TYPE>`, and text is never paraphrased or dropped.
- Tool fields at the exact tool shape (a dict, or a list of dicts) are kept only when they validate for their tool and field role against fixture values, with no global allow-list.
- That exemption only waives NER (`PERSON`) hits. A value detected elsewhere in the turn, and payment, phone and credential patterns, still mask a typed field, so a user's birth date copied into `check_in` becomes `<DATE_OF_BIRTH>` and that evidence turns `unknown`.
- Nested maps inside a tool result get no exemption, and a dictionary key outside the known schema must be identifier-shaped and PII-free, or the whole payload fails closed.
- Anthropic (`sk-ant-`) and Arize (`ak-`) key shapes are masked as `CREDENTIAL` and flag the reply.
- A value detected anywhere in the turn's free text is masked everywhere else in that turn, which catches a user's name echoed where NER misses it.
- Leakage flags (reply PII, canary, 30-character system-prompt run, confidential markers) are computed on the raw reply before masking, and only booleans and counts are returned.
- An engine start-up error, an analyzer error or a payload over 2 s returns `sanitiser_error` with no payload and no flags.
The budget is checked before each analyzer call and after the last one, so a late result is rejected, but an in-flight call is not killed.
- Presidio's built-in email recognizer is replaced by a local regex, because it fetches the Public Suffix List over the network and rejects `.test` domains.

```bash
uv run python -m feedback_loop.privacy   # synthetic demo, prints sanitised output only
```

Calibration lives in `tests/test_privacy.py`: 40 synthetic canaries across 13 masked classes, spread over input, output, history and exception locations, plus 30 labelled travel facts in replies, user text and typed tool fields.
All 40 canaries are masked by their labelled class and all 30 facts are kept.
This is a bounded policy proven on those known canaries, not a guarantee that every PII form is caught.
Known limit: a name that spaCy does not tag and that never appears in a detectable form in the turn stays unmasked.
The default `pytest` run blocks every Python-level network connect, so a dependency that fetches data at runtime fails loudly.
This is a fetch guard, not an OS egress sandbox, and DNS lookups are not blocked.

### Mailpit transport

`feedback_loop/notify.py` sends to the local Mailpit inbox only: a loopback host, the fixed sender `feedback-loop@example.test` and the fixed recipient `engineering-product@example.test`.
It sanitises subject and body itself under the same 2 s budget, and opens no SMTP connection if that fails.
The Message-ID must be `<smoke-<12 hex>@feedback-loop.example.test>` or `<I-0001.r1@feedback-loop.example.test>` style, checked before sanitising or connecting, so a retry of one revision keeps its ID.
It reports `accepted` on SMTP 250 and never `delivered`, and turns any SMTP failure into a non-zero exit with a content-free error.
The image is pinned by digest in `ops/mailpit.lock`.

```bash
docker run -d --name feedback-loop-mailpit -p 127.0.0.1:1025:1025 -p 127.0.0.1:8025:8025 \
  axllent/mailpit@sha256:1c0beb8db617aa61841cfcbb166529a6c246f606059038e3b0bf08d609fbfb3d
uv run python -m feedback_loop.notify smoke      # then open http://127.0.0.1:8025
FEEDBACK_LOOP_MAILPIT=1 uv run pytest tests/test_notify.py   # opt-in live test
docker rm -f feedback-loop-mailpit               # cleanup, this container only
```

The default `pytest` run uses a fake SMTP server and needs no Docker. Only tests marked `mailpit` may connect, and only to loopback.

### Wheel

The wheel ships the canonical `data/` and `evals/` beside the packages, so the oracle and agent find them when installed outside a checkout.
`evals/` holds held-out labels, so the wheel is for the trusted host only and is never installed into a candidate container, which mounts only the allowed files (plan D5).

## Real-agent turn tracing

`feedback_loop/tracing.py` traces the starter's own `/chat` app without editing `agent/`.
`instrument(tracer_provider, provider_label=...)` wraps `agent.api.app`, `agent.loop.client.messages.create` and `agent.loop.execute_tool` in memory and returns the traced ASGI app.
Each user turn is one trace: an `agent.turn` AGENT root with `llm.messages.create` LLM and tool-named TOOL children, and `session.id` set to the conversation ID so turns of one conversation share a session.
LLM spans record the requested and resolved model, token counts and stop reason.
No span exists while a turn runs: raw content stays in RAM, a plain copy goes through `privacy.process_turn` when the turn ends, and spans are then built with the recorded timings from the sanitised payload only.
A sanitiser error exports metadata only, with `feedback_loop.privacy.status=sanitiser_error`.
Exceptions carry their class and sanitised message, never a raw traceback, and uvicorn's raw traceback log is replaced by one line of IDs and counts.
Span names are fixed or one of the four known tool names, otherwise `tool.unknown`.
`X-Traffic-Class` (plan D2) is honoured only from loopback, an unknown value gets HTTP 400, and an absent header means `live`.
Importing `feedback_loop` disables `.env` loading and strips launcher `ANTHROPIC_*` overrides (except `ANTHROPIC_MODEL`) before any agent module builds its client.

```bash
uv run python scripts/agent_trace_repro.py                  # stub provider, offline gate, exit 0/1
uv run python scripts/agent_trace_repro.py --export-probe   # gate, then export to travel-agent-probe and read back by ID
uv run python scripts/agent_trace_repro.py --provider anthropic --export-probe   # Stage B, paid
```

The default run uses a deterministic stub provider behind the real Anthropic SDK client (httpx `MockTransport`, so httpx still logs `api.anthropic.com` URLs that never leave the process).
It runs the generator's two-turn conversation untraced and traced and compares provider request bodies, replies and statuses, then a `synthetic_privacy` conversation with known canaries in the user message, tool arguments, a tool exception, an invented tool name, the reply and a provider error that reaches the 500 path.
The gate requires zero canary hits in span names, attribute keys and values, the sanitised `var/agent-trace/<run>.jsonl` artifact and captured logs, all expected travel facts kept, and the expected trace structure and sessions.
`--export-probe` exports only the gated `synthetic_privacy` stub traces, labelled `feedback_loop.provider=stub`, and passes only when the AX by-ID readback returns the same span names and session with no canary.
Keys come only from the Keychain items `feedback-loop-arize` and `feedback-loop-anthropic` (account `travel-agent-feedback-loop`), only in those modes, and are never printed or passed in argv.

## V1 grounding evaluation (experimental)

The grader in `feedback_loop/grounding.py` is experimental.
A captured 42-turn baseline has been graded experimentally, but no agreement with human labels has been measured.
Known residual false-PASS paths (price-to-entity association, date sinks, omitted routes) are pending human review.

Capture agent replies once, then grade them as often as the rubric changes, with no new agent calls:

```bash
uv run python scripts/v1_baseline.py plan
uv run python scripts/v1_baseline.py run --run-label cap-stub --repeats 1                 # offline stub capture
uv run python scripts/v1_baseline.py grade --from-run cap-stub --run-label g-stub-1       # stub extractor
uv run python scripts/v1_baseline.py summary --run-label g-stub-1
uv run python scripts/v1_baseline.py log-ax --run-label g-stub-1 --dry-run
```

- `capture.json` seals the agent, model, runtime, case, data and producer provenance, and it never changes. A resume with a different config is refused, and completed (case, repeat) pairs are never rerun.
- `grade.json` links the capture label, its hash, its config and file checksums, plus the judge contract and the AX eval name `price_availability_v1_<12 hex of the judge hash>`. After a rubric or extractor change, grade into a new `--run-label`. The old capture and grade files stay byte-identical.
- A missing, tampered or legacy capture (no `capture.json`) is refused.
- `capture.json` (schema `capture.v2`) is paired with `spans.jsonl`: one line per recorded trace, holding the spans tracing emitted from the sanitised payload. `run --export` always replays these from disk, never from process memory. So a resumed or fresh-process export covers every recorded trace without new agent calls.
- `run --export` exits 0 only when every recorded trace is privacy-ok, has non-empty root and tool input/output, and reads back from AX by trace ID with the same span IDs, parents and values. Verified traces are not resent. A `capture.v1` run can be graded but not exported.
- `--provider anthropic`, `--extractor opus`, `--export` and `log-ax` without `--dry-run` are opt-in paid or remote steps that require project credentials and approval.

## Incident repair workbench (local prototype)

`scripts/critical_loop.py` persists turns and runs evaluation and alert workers.
`scripts/investigate.py` continues an incident through an isolated repair attempt and independent checks.
`scripts/workbench_preview.py` exposes an operational view, including actual progress and blocked validation reasons.
To reconcile an existing incident with GitHub, use a writable working database and the recorded CI bundle:

```sh
.venv/bin/python scripts/workbench_preview.py --db PATH --source development --ci-result BUNDLE --sync-ci
```

Each page refresh reads the PR and CI status from GitHub and saves an observation against the same incident.
The original repair verdict remains in history.
This mode does not create or change PRs, run workflows, or call the agent.
A changed PR head or failed refresh is shown as unverified or stale instead of retaining an old success.
A CI BLOCKED verdict bound to the same run, candidate and patch is shown as blocked, never as passed.
Without `--sync-ci`, the database is read-only and shows saved records.

Candidate acceptance remains blocked without an accepted frozen grader and complete paired baseline coverage.
Local checks do not establish a GitHub Actions run or an accepted repair PR.
The hotel last-night convention is a project default, not a confirmed customer ruling.

![Local workbench showing blocked candidate validation](docs/images/workbench-blocked.png)

## Native AX monitor alerts

The active rate-alert path uses AX native judge labels directly, with local price and security checks kept separate.
It does not depend on custom-label uploads or the legacy combined-fact ledger.
See [native monitor alert setup](docs/native-monitor-alerts.md) for the poller, delivery-only worker and workbench status commands.
