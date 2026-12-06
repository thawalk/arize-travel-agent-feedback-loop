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
