# Native AX monitor alerts

The active rate-alert path is AX native judge results -> AX monitor -> local poller -> durable outbox -> Mailpit.
It does not upload or combine custom evaluation labels.
Local price, availability and security checks remain separate in the workbench.
The three rate families are clarification, tool correctness and helpfulness.
Their monitors average the pinned `native_quality.active_spec` score over live root spans in a moving 24-hour window and trigger below 0.95.
Only each judge's decisive labels count, so UNKNOWN and missing judgments are excluded rather than treated as passes.
These are rates of evaluated requests, not a claim of complete request coverage.

Run the poller against the chosen application database:

```sh
uv run python scripts/ax_monitor_bridge.py --loop --db PATH/runtime.sqlite3 --status PATH/ax-monitor-status.json --watch clarification=MONITOR_ID --watch tool_correctness=MONITOR_ID --watch helpfulness=MONITOR_ID
```

Run the existing delivery lane against the same database to send queued emails without starting an evaluator or repair agent.

```sh
uv run python scripts/critical_loop.py worker --deliver-only --db PATH/runtime.sqlite3
```
Mailpit is a local demo inbox, not a real engineering inbox.
A new unmuted trigger episode creates one incident and email, repeated polls do not resend, and a clear followed by another breach creates a new episode.
Native monitor alerts request human investigation and do not start automatic repair.
`--repair-handoff` is rejected because native judge labels alone do not establish a supported code repair.
The existing local price/availability repair workflow is unchanged.

Export future sanitized local traces and read native evaluation results in the existing quality worker, without uploading labels.
Start this before sending new demo traffic.
The explicit first-start flag sets the trace cursor to the current database end, so older captures are not exported again.
Existing trace cursors resume without resetting, are bound to their source database, and advance only after accepted exports or deliberately excluded rows.
AX-imported rows and privacy-failed captures are excluded.
Valid error traces can have empty replies or tool results and still export.
Malformed span packs are counted and skipped so they cannot block later valid traces or native-result reads.

```sh
uv run python scripts/critical_loop.py quality-worker --db PATH/runtime.sqlite3 --config PATH/native-tasks.json --loop --interval 30 --alert-mode ax --cursor PATH/quality-cursor.json --trace-cursor PATH/trace-cursor.json --trace-from-now
```

HTTP acceptance does not mean immediate visibility or completed evaluation in AX.
Failed exports stay pending for a later tick, and accepted traces are not repeatedly sent.
AX judgment retrieval continues independently when trace delivery fails or another exporter holds the cursor lock.
As with ordinary HTTP telemetry delivery, a lost acknowledgment or cursor write can cause the same trace IDs to be retried.
No raw payload or custom evaluation-label SDK is used.

Show poller state in the standalone workbench:

```sh
uv run python scripts/workbench_preview.py --db PATH/runtime.sqlite3 --source development --ax-bridge-status PATH/ax-monitor-status.json
```

A connected poller is not proof of alert delivery.
Verify an actual triggered monitor, a matching incident and outbox Message-ID, and receipt in Mailpit before claiming the full path works.
A muted, no-data or invalid-source monitor is displayed as unavailable for alerting.
CONTROL monitors stay explicitly labelled synthetic plumbing checks on a separate database.

## Versioned tool route judge

The active `tool_correctness_ctx_v3_dev` adds ordered flight-route validation against a versioned public reference projected from `data/flights.json`.
The prompt, route snapshot and provenance are in `evals/native/tool_correctness_ctx_v3_*`.
The snapshot supplies flight numbers, origins and destinations, not dates or availability facts.
Unlisted flights or genuinely missing evidence remain UNKNOWN rather than becoming forced failures.
V2 tool judgments remain history, and unchanged helpfulness, clarification and security evaluator pins and contracts are retained.
Activation requires independently read-back evaluator identity and successful positive and negative calibration before switching the active source bundle and monitor.
The active V3 bundle was enabled after the same immutable judge labeled the genuine reverse-route example incorrect and the genuine matching-route example correct.
This two-example calibration is a scope check, not a measured production accuracy claim.
Helpfulness, clarification and security continue using their unchanged V2 evaluators and contracts.
