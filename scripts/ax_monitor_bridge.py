"""Poll native AX quality-rate monitors and queue human-investigation emails to Mailpit.

    uv run python scripts/ax_monitor_bridge.py --loop --db var/runtime.sqlite3 \\
        --watch clarification=<monitor id> --watch tool_correctness=<id> \\
        --watch helpfulness=<id>

No custom evaluation uploads or fact ledger are required. The pinned native judge names
and decisive labels come from native_quality.active_spec. Local checks stay separate. Alerts use
one incident/email per trigger episode, never an automatic repair. A separate delivery
worker drains the normal outbox. CONTROL mode remains an explicit synthetic probe.
Only monitor reads are sent to AX. API credentials stay in memory.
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
from feedback_loop import native_quality, store  # noqa: E402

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
    parser.add_argument("--db", type=Path, default=store.DB_PATH)
    parser.add_argument("--status", type=Path, default=bridge.STATUS_PATH)
    parser.add_argument("--interval", type=float, default=bridge.POLL_S)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--repair-handoff", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.interval < 5:
        parser.error("--interval below 5 s would only hammer AX, its monitors evaluate far slower")
    if args.repair_handoff:
        parser.error(
            "native AX monitor alerts require human investigation; --repair-handoff is unsupported"
        )
    if args.control and (Path(args.status).resolve() == bridge.STATUS_PATH.resolve()
                         or Path(args.db).resolve() == store.DB_PATH.resolve()):  # fmt: skip
        parser.error("--control needs its own --db and --status")
    base = {"poll_interval_s": args.interval, "mode": "control" if args.control else "production",
            "last_attempt_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "last_success_at": bridge.status(args.status).get("last_success_at")}  # fmt: skip

    def refuse(reason: str) -> int:
        print(json.dumps(bridge.config_error(args.status, reason, base), sort_keys=True))
        return 2

    try:
        watches = []
        for spec in args.watch:
            family, _, monitor_id = spec.partition("=")
            if family not in bridge.FAMILIES:
                raise ValueError("unknown family")
            name = (
                bridge.CONTROL_EVAL
                if args.control
                else native_quality.active_spec(family)["eval_name"]
            )
            watches.append(bridge.Watch(family, monitor_id, name))
    except ValueError:
        return refuse("watch_config_invalid")
    key = _key()
    if key is None:
        return refuse("ax_key_unavailable")
    fetch = _fetcher(key)
    conn = store.connect(args.db)
    try:
        while True:
            out = bridge.tick(conn, watches, fetch=fetch, control=args.control,
                              db_path=args.db, status_path=args.status,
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
