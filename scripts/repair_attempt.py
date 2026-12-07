"""Launch one repair attempt in a child process with an environment built from nothing.

    python scripts/repair_attempt.py control-context <out.json>
    python scripts/repair_attempt.py run --context <ctx.json> --out <dir>          # no key
    python scripts/repair_attempt.py run --context <ctx.json> --out <dir> --live   # real model

Without --live the child gets no key and reports only its environment variable names,
which is the offline environment proof. --live reads exactly the project Keychain item
into this process's memory and passes it to the child on stdin, never argv or env.
The child environment holds PATH, a private HOME (0700, under var/), the CA bundle and
PYTHON_DOTENV_DISABLED, so no proxy, base URL override, AX or GitHub token is present.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CA_BUNDLE = "/opt/homebrew/etc/openssl@3/cert.pem"
CHILD_S = 50 * 60  # outer guard over the 45 min attempt wall clock
KEYCHAIN = ("feedback-loop-anthropic", "travel-agent-feedback-loop")


def clean_env(home: Path) -> dict:
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(home),
        "PYTHON_DOTENV_DISABLED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "SSL_CERT_FILE": CA_BUNDLE,
    }


def keychain_key() -> str:
    service, account = KEYCHAIN
    out = subprocess.run(
        ["security", "find-generic-password", "-s", service, "-a", account, "-w"],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0 or not out.stdout.strip():
        raise SystemExit(f"Keychain item {service} unavailable (exit {out.returncode})")
    return out.stdout.strip()


def run(args) -> int:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    home = ROOT / "var" / "repair-home" / uuid.uuid4().hex
    home.mkdir(parents=True, mode=0o700)
    key = keychain_key() if args.live else None
    argv = [
        sys.executable,
        "-E",
        "-s",
        "-m",
        "feedback_loop.repair",
        str(Path(args.context).resolve()),
        str(out),
    ]
    stdin = (key or "") + "\n"
    try:
        proc = subprocess.run(
            argv, cwd=ROOT, env=clean_env(home), input=stdin, text=True, timeout=CHILD_S
        )
    finally:
        shutil.rmtree(home, ignore_errors=True)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    ctx = sub.add_parser("control-context")
    ctx.add_argument("path")
    r = sub.add_parser("run")
    r.add_argument("--context", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.cmd == "control-context":
        os.environ["PYTHON_DOTENV_DISABLED"] = "1"
        sys.path.insert(0, str(ROOT))
        from feedback_loop.repair import control_context

        Path(args.path).write_text(json.dumps(control_context(), indent=2) + "\n")
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
