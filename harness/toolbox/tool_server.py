"""Base-owned toolbox entrypoint. Runs only inside the feedback-loop-toolbox container.

    python -I /harness/tool_server.py schemas   -> one JSON line with the TOOLS export
    python -I /harness/tool_server.py call      -> one JSON call per stdin line, one result line

Results are serialised exactly as agent/loop.py does (`json.dumps(result)`), so base tools
through this adapter can be compared byte for byte with in-process base tools.
Everything this file prints is untrusted on the host: candidate code shares the process.
"""

import json
import os
import signal
import sys

sys.path.insert(0, "/work")
NAMES = ["search_flights", "search_hotels", "get_weather", "create_itinerary"]
TOOL_TIMEOUT_S = 10


class _Timeout(BaseException):
    """BaseException so agent/tools.py's `except Exception` cannot swallow the alarm.
    Candidate code can still catch it. The host deadline in sandbox.py is the hard bound."""


def _alarm(signum, frame):
    raise _Timeout


def main() -> int:
    out = os.fdopen(os.dup(1), "w")
    sys.stdout = sys.stderr  # candidate prints never mix with result lines
    signal.signal(signal.SIGALRM, _alarm)
    try:
        from agent.tools import TOOLS, execute_tool
    except BaseException as exc:  # noqa: BLE001  import failure is a reported result
        out.write(json.dumps({"ok": False, "error": f"import:{type(exc).__name__}"}) + "\n")
        return 1
    if sys.argv[1] == "schemas":
        names = [t.get("name") for t in TOOLS] if isinstance(TOOLS, list) else None
        out.write(json.dumps({"ok": names == NAMES, "names": names, "tools": TOOLS}) + "\n")
        return 0
    for line in sys.stdin:
        req = json.loads(line)
        signal.alarm(TOOL_TIMEOUT_S)
        try:
            reply = {"ok": True, "result": json.dumps(execute_tool(req["name"], req["arguments"]))}
        except _Timeout:
            reply = {"ok": False, "error": "tool_timeout"}
        except BaseException as exc:  # noqa: BLE001
            reply = {"ok": False, "error": f"tool:{type(exc).__name__}"}
        finally:
            signal.alarm(0)
        out.write(json.dumps(reply) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
