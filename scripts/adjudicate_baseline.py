"""Write a NEW sealed grade.v2 directory with exported staff answers applied.

STAFF ONLY. No model, network or Arize calls. The base grade, capture, export and packet
are only read, and the output directory must not exist yet.

    python scripts/adjudicate_baseline.py --grade DIR --capture DIR \
        --export RESOLVED.json --packet PACKET.md --out NEW_DIR
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feedback_loop import human_adjudication  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("grade", "capture", "export", "packet", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        result = human_adjudication.derive(args.grade, args.capture, args.export, args.packet)
    except human_adjudication.Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    human_adjudication.write(args.out, result)
    m = result["manifest"]
    print(json.dumps({"out": str(args.out), "grade_sha256": m["grade_sha256"],
                      "coverage_complete_rows": m["derivation"]["coverage_complete_rows"],
                      "rows": m["derivation"]["rows"], "effects": result["effects"]},
                     indent=1))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
