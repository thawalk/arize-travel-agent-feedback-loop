"""Read GitHub PR/CI state and append a status receipt to an existing incident."""

import argparse
import json
from pathlib import Path

from feedback_loop import incident_status


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--ci-result", type=Path, required=True)
    args = p.parse_args()
    result = incident_status.sync(args.db, args.ci_result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("incident_id", "ci_status", "pr_state", "observed_at", "reasons")
            }
        )
    )
    return int(result["ci_status"] != "accepted")


if __name__ == "__main__":
    raise SystemExit(main())
