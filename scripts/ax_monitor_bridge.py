"""Poll the three native AX quality-rate monitors read-only and open app incidents.

    uv run python scripts/ax_monitor_bridge.py --once --ax-facts-state var/ax_facts.sqlite3 \\
        --watch clarification=<monitor id> --watch tool_correctness=<id> \\
        --watch helpfulness=<id>
    uv run python scripts/ax_monitor_bridge.py --loop ...            # every --interval s
    uv run python scripts/ax_monitor_bridge.py --once --control --db <own control DB> \\
        --status <own status file> --watch clarification=<CONTROL monitor id>

Without --repair-handoff every incident is for a human. With it, a new incident with a
trusted failing-turn mapping is offered once to store.monitor_repair_handoff (A's adapter),
which applies the existing repair gate.
Only a GraphQL read query is sent to AX, with the project key read from Keychain into memory.
Email goes through the existing outbox, which the serve worker delivers.
The expected fact eval comes from feedback_loop.ax_facts (source-owned policy identity).
Control mode watches only the allowlisted CONTROL monitor and its synthetic eval, on its own
DB and status file, and may override AX mute for it. It never touches production state.
Prints one JSON line. Exit 0 when every monitor was read, validated and has a definite
status, 2 otherwise (config error, AX unreachable, noData or unknown status).
"""

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import feedback_loop  # noqa: E402, F401  env scrub before anything else
from feedback_loop import ax_monitor_bridge as bridge  # noqa: E402
from feedback_loop import store  # noqa: E402

KEYCHAIN = ("feedback-loop-arize", "travel-agent-feedback-loop")
CA_BUNDLE = "/opt/homebrew/etc/openssl@3/cert.pem"  # local Zscaler trust, verify stays on


def _key() -> str | None:
    out = subprocess.run(
        ["security", "find-generic-password", "-s", KEYCHAIN[0], "-a", KEYCHAIN[1], "-w"],
        capture_output=True, text=True,
    )  # fmt: skip
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def _fetcher(key: str):
    import httpx

    client = httpx.Client(
        timeout=15, verify=CA_BUNDLE if os.path.exists(CA_BUNDLE) else True,
        headers={"x-api-key": key},
    )  # fmt: skip

    def fetch(monitor_id: str):
        r = client.post(bridge.GRAPHQL_URL, json={"query": bridge.QUERY,
                                                  "variables": {"id": monitor_id}})  # fmt: skip
        r.raise_for_status()
        body = r.json()
        if body.get("errors"):
            raise RuntimeError("graphql_error")
        return (body.get("data") or {}).get("node")

    return fetch


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--once", action="store_true")
    run.add_argument("--loop", action="store_true")
    parser.add_argument("--watch", action="append", default=[], metavar="FAMILY=MONITOR_ID")
    parser.add_argument("--ax-facts-state", type=Path, help="A's fact ledger (resolver)")
    parser.add_argument("--db", type=Path, default=store.DB_PATH)
    parser.add_argument("--status", type=Path, default=bridge.STATUS_PATH)
    parser.add_argument("--interval", type=float, default=bridge.POLL_S)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--repair-handoff", action="store_true",
                        help="offer new incidents to the app's existing repair gate")  # fmt: skip
    args = parser.parse_args(argv)

    if args.interval < 5:
        parser.error("--interval below 5 s would only hammer AX, its monitors evaluate far slower")
    if args.control and args.repair_handoff:
        parser.error("--repair-handoff is production only, CONTROL data is never repaired")
    if args.control and (Path(args.status).resolve() == bridge.STATUS_PATH.resolve()
                         or Path(args.db).resolve() == store.DB_PATH.resolve()):  # fmt: skip
        parser.error("--control needs its own --db and --status")
    base = {"poll_interval_s": args.interval, "mode": "control" if args.control else "production",
            "last_attempt_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "last_success_at": bridge.status(args.status).get("last_success_at")}  # fmt: skip

    def refuse(reason: str) -> int:
        print(json.dumps(bridge.config_error(args.status, reason, base), sort_keys=True))
        return 2

    if args.control:
        fact_eval, resolve = bridge.CONTROL_EVAL, (lambda *a: [])  # synthetic: no app turns
    else:
        try:
            from feedback_loop import ax_facts  # A's module: policy identity and resolver
        except ImportError:
            return refuse("policy_identity_unavailable")
        if args.ax_facts_state is None:
            return refuse("ax_facts_state_missing")
        fact_eval = None  # per family below

        def resolve(family, since, until):
            return ax_facts.failing_turns(args.ax_facts_state, family, since, until)

    try:
        watches = []
        for spec in args.watch:
            family, _, monitor_id = spec.partition("=")
            name = fact_eval or f"{family}_fact_{ax_facts.POLICY_SHA256[:12]}"
            watches.append(bridge.Watch(family, monitor_id, name))
    except ValueError:
        return refuse("watch_config_invalid")
    handoff = getattr(store, "monitor_repair_handoff", None) if args.repair_handoff else None
    if args.repair_handoff and handoff is None:
        return refuse("repair_handoff_unavailable")
    key = _key()
    if key is None:
        return refuse("ax_key_unavailable")
    fetch = _fetcher(key)
    conn = store.connect(args.db)
    try:
        while True:
            out = bridge.tick(conn, watches, fetch=fetch, resolve=resolve, control=args.control,
                              db_path=args.db, status_path=args.status, handoff=handoff,
                              interval_s=args.interval)  # fmt: skip
            print(json.dumps(out, sort_keys=True), flush=True)
            if args.once:
                return 0 if not out["degraded"] else 2
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
