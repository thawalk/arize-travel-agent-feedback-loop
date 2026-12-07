"""Diagnostic only: call the CURRENT agent tools on the recorded reproducer requests.

Tool-only, no model, never an agent failure and never a CI invariant. It reports
whether today's tools still return what the frozen baseline recorded and what the
independent oracle says is beyond truth. Exit 0 whatever it finds, 1 only if a tool
call itself raises.

    uv run python scripts/tool_repro.py
"""

import json
import os
import sys

os.environ["PYTHON_DOTENV_DISABLED"] = "1"  # before agent.config is imported

from agent.tools import TOOL_FUNCTIONS  # noqa: E402
from feedback_loop import oracle  # noqa: E402


def main() -> int:
    status = 0
    print("[tool_reproducer] current agent tools called directly, no model")
    for rec in oracle.REPRODUCERS["records"]:
        print(f"{rec['case_id']} {rec['tool']}({json.dumps(rec['args'])})")
        try:
            rows = TOOL_FUNCTIONS[rec["tool"]](**rec["args"])
        except Exception as exc:
            print(f"  current tool raised {type(exc).__name__}")
            status = 1
            continue
        same = "yes" if rows == rec["observed"] else "no"
        print(f"  matches recorded baseline: {same}")
        print(f"  current beyond truth : {oracle.beyond_truth(rec['tool'], rec['args'], rows)}")
    return status


if __name__ == "__main__":
    sys.exit(main())
