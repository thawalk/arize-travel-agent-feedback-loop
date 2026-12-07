"""One 24h quality-rate check: read the backend DB read-only, update monitor state, email.

    uv run python scripts/quality_monitor.py --once --source var/feedback_loop.sqlite3 \\
        --state var/quality_monitor.sqlite3
    uv run python scripts/quality_monitor.py --once --control --source <fixture> --state <own>

Prints a human-readable summary, then one JSON line {"report": ..., "monitor": ...}.
--control tags every message CONTROL and needs a state DB created in control mode.
Exit 0 when the check ran (alerts or not), 2 when the source was unavailable.
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import feedback_loop  # noqa: E402, F401  env scrub before anything else
from feedback_loop import notify, rate_monitor  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--once", action="store_true", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--smtp-port", type=int, default=1025)
    args = parser.parse_args(argv)

    now = dt.datetime.now(dt.UTC)
    source = rate_monitor.read_source(args.source)
    report = (rate_monitor.unavailable(source) if isinstance(source, str)
              else rate_monitor.rates(*source, now))  # fmt: skip
    report["control"] = args.control
    state = rate_monitor.connect_state(args.state, control=args.control)

    def send(subject, body, *, message_id):
        return notify.send(subject, body, message_id=message_id, port=args.smtp_port)

    monitor = rate_monitor.tick(state, report, control=args.control, now=now, send=send)
    state.close()

    tag = "CONTROL " if args.control else ""
    print(f"{tag}quality monitor {now.isoformat()} source={report['status']}"
          + (f" ({report['reason']})" if report["status"] != "ok" else ""))  # fmt: skip
    for family, m in (report["families"] or {}).items():
        rate = "n/a" if m["fail_rate"] is None else f"{m['fail_rate']:.2%}"
        print(f"  {family:18} fail {m['fail']}/{m['scored']} = {rate:>7}  eligible "
              f"{m['eligible']} unknown {m['unknown']} missing {m['missing']}"
              f"{'  BREACH' if m['breach'] else ''}")  # fmt: skip
    for d in monitor["deliveries"]:
        print(f"  delivery seq={d['seq']} {d['status']} {d['message_id']}")
    print(json.dumps({"report": report, "monitor": monitor}, sort_keys=True))
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
