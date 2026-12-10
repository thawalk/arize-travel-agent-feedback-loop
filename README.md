# Travel Agent Feedback Loop

> A local prototype that turns travel-agent failures into evidence-backed draft fixes while keeping evaluation policy, merge, and deployment under human control.

The business goal is to reduce **active human minutes per reviewed fix**, including triage, investigation, coding, test setup, and review.
The loop automates the mechanical work around that decision and leaves the final engineering judgment to a person.
Human-hours saved is **not measured yet** because there is no timed manual baseline or timed human review.

This project wraps Arize AX observability and evaluation around Arize's sample travel agent.
The agent searches local JSON fixtures rather than live travel inventory, and it cannot book anything.

[Offline quickstart](#five-minute-offline-quickstart) · [Architecture](#architecture) · [Evidence](#what-has-been-exercised) · [Evaluation policy](#evaluation-and-alert-policy) · [Trust boundaries](#trust-boundaries)

## Customer problem

The starter agent was being tested manually before a broader rollout.
The customer needed a repeatable way to detect bad recommendations, understand failures, propose a code fix, and prove that the fix did not regress previously working behavior.

The discovery priorities shape the implementation:

- A single fabricated price or availability claim should create an incident.
- Wrong destinations, tool issues, and unhelpful answers should be monitored over a rolling 24-hour window.
- A second generic failure in one session should alert the team.
- PII must be removed before data reaches an observability system.
- A draft PR must show the code checks and the verdict from the frozen evaluation suite.
- A human must review the PR before merge or deployment.
- A cheaper model is useful only if it passes the same quality contract.

## Architecture

```mermaid
flowchart LR
    U[User] --> A[Starter travel agent]
    A --> P[Post-turn privacy boundary]
    P --> D[(SQLite audit store)]
    P --> X[Arize AX traces]

    D --> L[Local critical checks]
    X --> J[Native AX judges]
    J --> M[24-hour AX monitors]
    M --> B[Local monitor bridge]

    L --> I[Incident and durable outbox]
    B --> H[Human investigation]
    I --> H

    I -->|Eligible DEV incident and explicit opt-in| R[Bounded repair agent]
    R --> S[No-network candidate sandbox]
    S --> G[Local checks and trusted CI]
    G -->|ACCEPT| PR[Draft repair PR]
    G -->|Eligible inconclusive CI result| Report[Draft for investigation]
    G -->|Other blockers| H
    PR --> H
    Report --> H
```

There are two model roles.
The travel agent answers users, while a separately authorized repair agent can inspect one sanitized DEV incident and propose a bounded patch.
Native AX monitor alerts, security findings, and repeated generic errors go to a human rather than automatically starting repair.

The privacy boundary runs after the user response is produced but before spans, SQLite records, files, logs, email, or PR text are built.
It detects and records security signals, but it is not a pre-response content blocker.

## What is implemented

| Area | Current implementation | Deliberate boundary |
|---|---|---|
| Capture | Real starter-agent turns become OpenInference AGENT, LLM, and TOOL spans with session linkage, then sanitized turns and span packs are committed to SQLite before the integrated response is released. | Chat history remains in process memory, while SQLite is the durable audit and workflow store. |
| Evaluation | Fixture-grounded price and availability checks run locally, while pinned AX judges cover helpfulness, clarification, tool correctness, and semantic security. | UNKNOWN and missing evidence never become PASS, and two route controls are only scope calibration. |
| Alerting | Local critical checks create deduplicated incidents and a durable outbox, while native AX monitors feed a local bridge. | Mailpit accepts demo mail at loopback `.test` addresses rather than providing real engineer paging. |
| Repair | An opt-in repair lane gives one model six fixed tools and sanitized DEV context, while candidate code runs in a no-network Docker sandbox. | The model cannot see held-out cases, the trusted oracle, secrets, a shell, or a GitHub token. |
| Validation | Unit checks, a base-failing and candidate-passing regression, 27 hotel boundary assertions, and a frozen paired golden gate can block a proposal. | The grader records the repair verdict separately from the workflow status. |
| Publication | The publisher sends eligible candidates to trusted CI, which can open a repair draft or an [investigation draft](#candidate-acceptance-contract). | Nothing approves, marks ready, merges, deploys, or restarts the agent. |
| Operations | The workbench shows turns, coverage, findings, incident chronology, delivery, repair stages, and recorded CI state from one selected database. | Missing or stale evidence is displayed as unavailable rather than inferred. |

## What has been exercised

**Paris hotel repair · [Draft PR #7](https://github.com/thawalk/arize-travel-agent-feedback-loop/pull/7) · [GitHub Actions](https://github.com/thawalk/arize-travel-agent-feedback-loop/actions/runs/48331248172)**

Two Paris hotel searches for April 3–7, 2026 returned Le Marais Boutique even though it was unavailable for the last night.
The system grouped both occurrences under **I-0011**, sent two alerts and ran one repair attempt.
The bot opened the draft **49 minutes 37 seconds** after the first request.
That includes model and CI waits, so hands-on time savings remain unmeasured.

The patched agent generated 36 fresh answers locally and another 36 in GitHub Actions.
Both runs compared the answers with the same frozen baseline.
The Paris case (G16) improved from 0/3 to 3/3, and overall passes rose from 15/36 to 27/36.
Nine answers still failed on cases that already had failures.
No case lost a pass.

**Other recorded runs**

| Evidence | Result | What it does not prove |
|---|---|---|
| Published implementation baseline, 9 December 2026 | Commit [`6ea63ae`](https://github.com/thawalk/arize-travel-agent-feedback-loop/commit/6ea63aebc2f701e9a06e57d0f549bcb455035886) passed [infrastructure CI](https://github.com/thawalk/arize-travel-agent-feedback-loop/actions/runs/48267568390) after 549 fast tests with one opt-in Mailpit skip and the hosted sandbox step. | This run verifies that implementation baseline, not candidate acceptance. |
| Native AX alert path, 9 December 2026 | A genuine active V3 tool-monitor trigger created incident I-0006 and one deduplicated Mailpit receipt under [the native monitor policy](docs/native-monitor-alerts.md). | This proves one local demo episode, not external email delivery, hourly alert latency, complete evaluation coverage, or monitor accuracy. |
| Fresh flight repair rehearsal | The repair agent proposed a real fix and the host gate accepted it, but trusted CI later BLOCKED it because one case was inconclusive. | It was not an accepted PR or an uninterrupted alert-to-approval cycle. |
| Earlier hotel regrade | After a grader correction, CI regraded saved answers and produced [draft PR #5](https://github.com/thawalk/arize-travel-agent-feedback-loop/pull/5) through [trusted CI](https://github.com/thawalk/arize-travel-agent-feedback-loop/actions/runs/48252520930). | It was cached evidence, not a fresh agent run, customer approval, merge, deployment, or the same cycle as the flight repair. |
| Negative control in local Docker | A patch that wrongly required availability on checkout day passed unit and regression tests but failed 14 of 27 independent date checks. | The grader stopped before any model calls, so this separate run tested only the code checks. |

The historical screenshot below shows a blocked candidate in the local workbench.
It is a recorded example rather than the current state of a newly created database.

![Historical local workbench showing blocked candidate validation](docs/images/workbench-blocked.png)

## Five-minute offline quickstart

The project toolchain uses Python 3.12 and [uv](https://docs.astral.sh/uv/).
The default path below uses a deterministic provider stub, makes no model or AX calls, needs no credentials, and does not start Docker or SMTP.
`uv sync` may download the locked dependencies when they are not already cached, while the two runtime checks are offline.

```bash
uv sync --frozen
export PYTHON_DOTENV_DISABLED=1

uv run python -m feedback_loop.oracle
uv run python scripts/agent_trace_repro.py
```

The oracle command verifies the 13-case fixture contract and the two recorded starter-tool defects.
The tracing command runs the real starter API and tool loop behind an `httpx` mock transport, compares traced and untraced behavior, checks the privacy canaries, and writes a new timestamped sanitized artifact under `var/agent-trace/`.
Log lines may mention `api.anthropic.com`, but the mock transport does not open a network connection.

Expected completion signals are `inventory: 13 cases, 0 mismatches` from the oracle and exit code `0` from the tracing gate.

### Open an empty local workbench

Use a new database rather than any recorded rehearsal database.
The first command refuses to overwrite an existing demo database.

```bash
README_DEMO_DB=var/readme-demo.sqlite3
if [ -e "$README_DEMO_DB" ]; then
  echo "$README_DEMO_DB already exists, choose a new path" >&2
else
  uv run python scripts/critical_loop.py status \
    --db "$README_DEMO_DB" > /tmp/readme-demo-status.json
  uv run python scripts/workbench_preview.py \
    --db "$README_DEMO_DB" \
    --source control \
    --fixture-progress \
    --port 8791
fi
```

Open `http://127.0.0.1:8791/ops/`.
The summary should show an empty selected database, and the fixture progress panel is explicitly labeled as fixture data.
The workbench is read-only unless `--sync-ci` is supplied with a recorded CI bundle.

## Live demo lanes are explicit and opt-in

None of these commands belongs in the offline quickstart.
Live agent, extractor, AX, and repair modes can spend money or write remote state.

The original starter interfaces remain available as `uv run python -m agent.chat` and `uv run uvicorn agent.api:app`.
For direct starter use, provide `ANTHROPIC_API_KEY` to that one process from your terminal or secret manager and keep `PYTHON_DOTENV_DISABLED=1`.
Do not create a `.env` file for this project.

The integrated macOS demo reads project-scoped credentials from the system Keychain, keeps them in memory, and never accepts secret values in argv.
A bounded live server and evaluator session uses a fresh database:

```bash
PYTHON_DOTENV_DISABLED=1 uv run python scripts/critical_loop.py serve \
  --db var/live-demo.sqlite3 \
  --provider anthropic \
  --workbench development \
  --port 8765
```

```bash
PYTHON_DOTENV_DISABLED=1 uv run python scripts/critical_loop.py worker \
  --db var/live-demo.sqlite3 \
  --extractor opus \
  --seconds 300
```

The worker command starts local evaluation and delivery lanes.
It expects a separately managed loopback Mailpit service for demo mail, and SMTP acceptance still means accepted rather than delivered.

Remote trace export is a separate consent step:

```bash
PYTHON_DOTENV_DISABLED=1 uv run python scripts/agent_trace_repro.py --export-probe
```

That command exports only gated synthetic stub traces and then verifies them by trace ID.
A real Anthropic trace run additionally requires `--provider anthropic` and is paid.

Repair is intentionally absent from the commands above.
`critical_loop.py worker --help` documents `--repair-lane` as paid repair consent and `--repair-publish` as additional consent to push an accepted branch and dispatch trusted CI.
Use those flags only with a fresh database, a clean checkout at current main, an authenticated GitHub session, and an operator watching the run.

TLS verification stays enabled in every remote lane.
For a corporate proxy, point `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` at the trusted corporate root CA instead of disabling verification.

## Evaluation and alert policy

| Signal | Trigger | Route |
|---|---|---|
| Price or availability grounding | One definite local FAIL on a live turn | Incident, durable email, and repair eligibility only when the incident has supported DEV tool evidence |
| Security | Definite local or native semantic FAIL | Human-only incident with no repair job |
| Generic application error | Second and each later fallback reply in the same stored session history | Human-only incident |
| Clarification, tool correctness, helpfulness | Native AX pass rate below 95% over a moving 24-hour window | Human investigation through the AX monitor bridge |

The native rates include only decisively scored PASS or FAIL results on live root turns.
UNKNOWN and missing judgments are excluded, so a 95% rate is not a claim of 95% coverage across all requests.
The AX schedules are hourly and the local bridge polls every 30 seconds.
Those intervals do not establish a 30-second alert SLA, an hourly alert SLA, or complete monitoring coverage.

[Local code](feedback_loop/grounding.py) already compares a recommended flight’s origin and destination with the requested route.
The AX judge could miss a reversed flight when a tool result included the flight number but omitted its route.
We added the origin and destination for [28 flight numbers](evals/native/tool_correctness_ctx_v3_dev.txt) to the V3 prompt so AX could check the tool result independently.
We checked the judge on one reversed flight and one matching flight, then verified that a real AX alert reached Mailpit through the bridge.
A local route mismatch alone does not make an incident eligible for automatic repair.
Other judge families retain their pinned V2 contracts.

### Candidate acceptance contract

A candidate can reach `ACCEPT` only when all of these checks are conclusive:

1. The patch touches only `agent/tools.py`, `agent/prompt.py`, and the incident's regression test.
2. Unit tests pass, the regression fails on the base and passes on the candidate, and all 27 hotel boundary assertions pass.
3. The demo acceptance suite runs 12 single-turn scenarios three times each, for 36 candidate answers.
   The separate multi-turn flight and hotel pricing scenario remains in the 13-case source catalogue and falls outside this gate.
4. The target DEV case reaches 3 of 3 passes.
5. No case loses a pass, gains a refusal, becomes UNKNOWN, or has incomplete coverage.
6. Candidate code and tests run without network, secrets, repository metadata, the oracle, or held-out labels.

**Fresh runs and regrades.**
In a fresh run, the agent generates new answers locally and again in CI, as it did for PR #7.
To test a grader change against the same replies, CI can [regrade saved answers](scripts/evidence_replay.py) from a trusted run, as it did for PR #5.
CI verifies the patch, inputs and recorded evidence match, reruns the code checks and grades the saved replies with zero model calls.
Mismatched or incomplete evidence blocks the regrade.

**When a draft opens.**
A local `ACCEPT` lets the publisher submit the patch to trusted CI.
A fresh local run blocked solely by an [eligible inconclusive finding](feedback_loop/candidate_grade.py) can also go to CI for a fresh attempt if every turn ran, the target passed 3/3 and all other checks passed.
Missing turns, runner errors or a known regression block that retry.

A trusted CI `ACCEPT` opens or refreshes a repair draft.
If inconclusive coverage is the only CI blocker and every other check passes, a [separate workflow](scripts/report_repair_proposal.py) can open an **Inconclusive** draft for investigation.
The verdict stays `BLOCKED`.
Engineering review is required before merge, and the system has no deploy action.

## Trust boundaries

- The privacy layer masks supported PII and credential patterns before persistence or export and fails closed on sanitizer errors.
- The privacy calibration covers known synthetic canaries, not every possible PII form.
- Security detection records a post-turn failure and routes it to a human, but it does not rewrite or block the reply already returned to the user.
- The raw starter keeps multi-turn chat context in memory until process restart.
- SQLite stores sanitized workflow and audit state across restarts.
- The repair model sees sanitized DEV evidence and fixed tools only.
- Held-out requests, labels, expected answers, and the trusted oracle stay outside repair context and PR bodies.
- Candidate execution is isolated in a read-only, non-root, no-network Docker sandbox with bounded CPU, memory, process count, and time.
- Mailpit binds to loopback with `.test` addresses and is a demo inbox rather than production paging.
- The publisher can create or refresh a draft PR, but it cannot approve, mark ready, merge, deploy, or force-push.

## Model decision

A cheaper model was tested rather than assumed to be equivalent.
On a frozen older candidate snapshot, Haiku 5.5 with thinking disabled was cheaper and faster than Haiku 4.5, but it failed 3 of 78 predefined non-regression cells across 42 turns per model.
The default therefore remains Haiku 4.5.
The AX comparison reused captures and covered only the 21 paired DEV examples per model, while the full protected comparison stayed local.

## Production path and current limits

The production design is a proposal, not a deployment or load test.
At the discovery target of about 100,000 requests per day, the local components map naturally to separate GCP chat and staff services, Cloud SQL for durable state, Pub/Sub with dead-letter queues for asynchronous work, Secret Manager, isolated Cloud Run repair jobs, and protected GitHub-hosted grading.
AX remains the hosted trace and native-evaluation plane and receives sanitized spans only.

The next production gates are concrete:

- Measure active human minutes for a manual fix and for review of a loop-generated PR.
- Measure evaluation coverage separately from pass rate and alert when coverage degrades.
- Validate judges against more human labels than the two route scope controls.
- Replace Mailpit with an owned paging or ticket destination and measure delivery health.
- Persist raw conversation history behind an explicit retention and access policy if chat is scaled beyond one process.
- Fix the prototype trace-export cursor that can miss a later commit sharing the same millisecond with a lower UUID.
- Load test the proposed GCP topology and confirm peak traffic, provider quotas, costs, latency, rollback, and service-level objectives.

## Repository map and provenance

```text
agent/                         Arize starter agent and four fixture-backed tools
data/                          Static flight, hotel, and weather fixtures
evals/                         Frozen cases, grader contract, and native judge references
feedback_loop/                 Privacy, tracing, storage, evaluation, alert, repair, and workbench code
scripts/                       Offline probes and explicit operational entrypoints
harness/toolbox/               Reviewed no-network candidate sandbox
.github/workflows/             Infrastructure checks and trusted candidate grading
docs/native-monitor-alerts.md  Active AX monitor and bridge operating contract
```

This repository is a private fork of `Arize-ai/sample-travel-agent` at `0080b11`.
The infrastructure baseline keeps `agent/`, `data/`, and `scripts/generate_traffic.py` unchanged from that starter so defects are reproduced before a repair is proposed.
Repair proposals live on separate incident branches and are not part of main until a human chooses to merge them.
