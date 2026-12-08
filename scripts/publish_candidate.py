"""Trusted publisher entrypoint (feedback_loop.publisher). NOT exercised live.

The restricted publisher token is read from stdin only with --token-stdin, never from
argv, the environment, the Keychain or `gh` OAuth. No token means BLOCKED, exit 2.

    publish_candidate.py publish --owner O --repo R --verdict V.json --patch P \\
        --candidate-sha SHA --main-sha SHA --fingerprint HEX --token-stdin
    publish_candidate.py preflight --owner O --repo R --token-stdin   # read-only

Exit 0 dispatched or deduplicated, 3 pending_correlation, 1 otherwise. Pending means the
dispatch was acknowledged and its run is not bound yet. Never run publish again for it: the
branch is already at the candidate, so a rerun would dispatch a second time.
"""

import argparse
import json
import sys
from pathlib import Path

from feedback_loop import publisher


def main(argv=None, stdin=sys.stdin) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("publish", "preflight"))
    ap.add_argument("--owner", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--token-stdin", action="store_true")
    ap.add_argument("--verdict", type=Path)
    ap.add_argument("--patch", type=Path)
    ap.add_argument("--candidate-sha")
    ap.add_argument("--main-sha")
    ap.add_argument("--fingerprint")
    args = ap.parse_args(argv)

    token = stdin.readline().strip() if args.token_stdin else ""
    if not token:
        print(json.dumps({"status": "blocked", "reasons": ["publisher_credential_missing"]}))
        return 2
    gh = publisher.RestGitHub(args.owner, args.repo, token)
    if args.command == "preflight":
        print(json.dumps(gh.preflight(), indent=2))
        return 0
    if not all((args.verdict, args.patch, args.candidate_sha, args.main_sha, args.fingerprint)):
        ap.error("publish needs --verdict, --patch, --candidate-sha, --main-sha, --fingerprint")
    result = publisher.publish(
        json.loads(args.verdict.read_text()),
        gh,
        candidate_sha=args.candidate_sha,
        main_sha=args.main_sha,
        patch=args.patch.read_bytes(),
        fingerprint=args.fingerprint,
    )
    print(json.dumps(result, indent=2))
    if result["status"] == publisher.PENDING:
        return 3
    return 0 if result["status"] in ("dispatched", "deduplicated") else 1


if __name__ == "__main__":
    sys.exit(main())
