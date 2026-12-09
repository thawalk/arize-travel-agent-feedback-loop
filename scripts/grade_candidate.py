"""Trusted candidate validation entrypoint (feedback_loop.candidate_grade).

Runs on the trusted host or in the main-pinned workflow. It never imports candidate code.
Without --live no model is called, so the verdict is BLOCKED with
`candidate_runner_unavailable`, which is the honest result until a live run is approved.
`--live actions-secret` reads the FEEDBACK_LOOP_ANTHROPIC secret alias, `--live stdin` one
private line, for example piped from the project Keychain item by the operator.

    python scripts/grade_candidate.py --patch P --base-sha SHA --target-case G16 \\
        --proposal proposal.json --frozen-grader F --base-grades DIR --out var/candidate-grades

`--ci-identity INCIDENT` replaces --proposal in CI, where the candidate commit, not a
repair proposal file, is the identity. Writes `<verdict_sha256>.json` (staff only) and
`<verdict_sha256>.repair.json` (DEV detail plus the coarse protected-set signal), and
never overwrites an earlier verdict. A live run also writes `<verdict_sha256>.evidence.jsonl`
(staff only, never repair context): each turn's reply, tool calls and raw extraction stages,
appended and fsynced before the turn is graded. Exit 0 only for ACCEPT.

`--replay-run-id N --source-candidate-sha SHA` (CI identity only, never with --live) is the
cached-evidence regrade: the same captured turns of trusted run N, checked by
scripts/evidence_replay.py, graded under the current kernel and frozen reference with fresh
sandbox gates and zero model calls. Its verdict says mode cached_evidence.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from feedback_loop import NO_KEY
from feedback_loop import candidate_grade as cg

SECRET_ENV = "FEEDBACK_LOOP_ANTHROPIC"  # the Actions secret name the workflow maps
ANTHROPIC_URL = "https://api.anthropic.com"
CA_FILE = "/opt/homebrew/etc/openssl@3/cert.pem"  # local Zscaler trust, verify stays on

# Missing inputs or inconclusive grades: the status is `error`, never `failure` or success.
INFRA = (
    "frozen_grader_",
    "base_grades_",
    "harness_incomplete:",
    "sandbox_unavailable",
    "candidate_runner_",
    "inventory_",
    "inconclusive:",
    "target_case_missing",
    "base_sha_not_found",
    "agent_source_hash_unverifiable",
    "sandbox_or_runner_error:docker",
    "sandbox_or_runner_error:schema_export",
    "sandbox_or_runner_error:agent_model_mismatch",
    "sandbox_or_runner_error:evidence_write_failed",
    "sandbox_or_runner_error:replay_",
    "replay_",
)


def statuses(verdict: dict) -> dict:
    unit = {"passed": "success", "failed": "failure"}.get(verdict["unit"]["status"], "error")
    if verdict["verdict"] == "ACCEPT":
        gate = "success"
    elif any(r.startswith(INFRA) for r in verdict["blocking_reasons"]):
        gate = "error"
    else:
        gate = "failure"
    return {"unit": unit, "gate": gate}


def _sandbox_factory():
    """The repair owner's ToolSandbox when it exists, else None (blocks, never passes)."""
    try:
        from feedback_loop.sandbox import ToolSandbox
    except ImportError:
        return None
    # Constructor per /tmp/arize-parallel-20261207/repair-api.json (repair-api-v1).
    return lambda base, cand, incident: ToolSandbox(
        base_root=base, candidate_root=cand, incident_id=incident
    )


def read_credential(source: str, environ=os.environ, stdin=sys.stdin) -> str | None:
    """The one credential boundary. `actions-secret` pops the workflow's
    FEEDBACK_LOOP_ANTHROPIC alias, so no child process inherits it. `stdin` reads one
    private line. Never ANTHROPIC_API_KEY (the package replaces it with a placeholder at
    import), the Keychain, an SDK profile or argv."""
    if source == "actions-secret":
        key = environ.pop(SECRET_ENV, None)
    elif source == "stdin":
        key = stdin.readline().strip()
    else:
        raise ValueError("credential source must be actions-secret or stdin")
    return key or None


def live_factories(key: str | None, frozen_path: Path | None, *, http_client=None):
    """Host-loop runner factory and extractor, both built from the explicit project key.
    No key, the package placeholder or no valid frozen grader gives (None, None), which
    validate() reports as candidate_runner_unavailable before any provider I/O."""
    if not key or key == NO_KEY:
        return None, None
    frozen, _ = cg.load_frozen_grader(frozen_path)
    if frozen is None:
        return None, None
    import anthropic

    import agent.config

    def client():
        return anthropic.Anthropic(api_key=key, base_url=ANTHROPIC_URL, max_retries=0,
                                   timeout=90.0, **({"http_client": http_client}
                                                    if http_client else {}))  # fmt: skip

    def runner_factory(sandbox):
        if agent.config.MODEL != frozen["agent_model"]:
            raise RuntimeError("agent_model_mismatch")
        return cg.host_runner(client(), sandbox)

    return runner_factory, cg.RecordingExtractor(client())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=Path, required=True)
    ap.add_argument("--base-sha", required=True)
    ap.add_argument("--target-case", required=True, help="DEV case from the verdict or context")
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--proposal", type=Path)
    who.add_argument("--ci-identity", metavar="INCIDENT_ID")
    ap.add_argument("--frozen-grader", type=Path)
    ap.add_argument("--base-grades", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--live", choices=("actions-secret", "stdin"))
    ap.add_argument("--github-output", type=Path)
    ap.add_argument("--replay-run-id", default="")
    ap.add_argument("--source-candidate-sha", default="")
    args = ap.parse_args(argv)
    replaying = bool(args.replay_run_id or args.source_candidate_sha)
    if replaying and not (args.replay_run_id and args.source_candidate_sha and args.ci_identity
                          and not args.live):  # fmt: skip
        ap.error(
            "--replay-run-id and --source-candidate-sha go together, CI identity only, "
            "never with --live"
        )

    patch = args.patch.read_bytes()
    if args.proposal:
        proposal = json.loads(args.proposal.read_text())
    else:
        proposal = {
            "incident_id": args.ci_identity,
            "base_sha": args.base_sha,
            "agent_source_hash": (cg.repair_source_hash() or (lambda root: ""))(cg.ROOT),
            "patch_sha256": cg.sha256(patch),
            "patch_path": str(args.patch),
            "regression_test_path": cg.regression_path(args.ci_identity),
            "summary": "ci identity from the candidate commit",
            "usage": {},
        }
    runner_factory, extract, observe = (None, None, None)
    args.out.mkdir(parents=True, exist_ok=True)
    evidence = args.out / f"evidence-{os.getpid()}.jsonl"
    if args.live:
        if args.live == "stdin" and os.path.exists(CA_FILE):
            os.environ.setdefault("SSL_CERT_FILE", CA_FILE)
        key = read_credential(args.live)  # before any agent module is imported
        runner_factory, extract = live_factories(key, args.frozen_grader)
        observe = cg.evidence_writer(evidence, canaries=(key,) if key else ())
        del key
    replay = None
    if replaying:
        import tempfile

        import evidence_replay

        try:
            with tempfile.TemporaryDirectory() as tmp:
                replay = evidence_replay.prepare(
                    run_id=args.replay_run_id, source_sha=args.source_candidate_sha,
                    incident=args.ci_identity, target_case=args.target_case,
                    base_sha=args.base_sha, patch=patch, expected_states=statuses,
                    workdir=Path(tmp))  # fmt: skip
        except Exception:  # API, git or artifact failure: a recorded error verdict, no fallback
            replay = {"reasons": ["replay_source_unreadable"], "runner_factory": None,
                      "extract": None, "provenance": {
                          "mode": evidence_replay.MODE, "source_run_id": args.replay_run_id,
                          "source_candidate_sha": args.source_candidate_sha,
                          "new_model_calls": 0}}  # fmt: skip
        runner_factory, extract = replay["runner_factory"], replay["extract"]
    verdict = cg.validate(
        proposal=proposal,
        patch=patch,
        base_sha=args.base_sha,
        target_case=args.target_case,
        frozen_grader=args.frozen_grader,
        base_grades=args.base_grades,
        sandbox_factory=_sandbox_factory(),
        runner_factory=runner_factory,
        extract=extract,
        observe=observe,
        replay=replay,
    )
    digest = verdict["verdict_sha256"]
    if evidence.exists() and not (args.out / f"{digest}.evidence.jsonl").exists():
        evidence.rename(args.out / f"{digest}.evidence.jsonl")
    for name, body in ((f"{digest}.json", verdict),
                       (f"{digest}.repair.json", cg.repair_view(verdict))):  # fmt: skip
        with open(args.out / name, "x") as f:  # never overwrite grade history
            json.dump(body, f, indent=2, ensure_ascii=False)
    states = statuses(verdict)
    if args.github_output:
        description = None
        context = {
            k: os.environ.get(k)
            for k in (
                "GITHUB_SERVER_URL",
                "GITHUB_REPOSITORY",
                "GITHUB_RUN_ID",
                "CANDIDATE_SHA",
                "FINGERPRINT",
            )
        }
        if verdict["verdict"] == "ACCEPT" and all(context.values()):
            from report_repair_proposal import pr_body, pr_title

            run_url = (
                f"{context['GITHUB_SERVER_URL']}/{context['GITHUB_REPOSITORY']}"
                f"/actions/runs/{context['GITHUB_RUN_ID']}"
            )
            parsed = (
                subprocess.run(
                    ["git", "apply", "--numstat", "--summary", "-"],
                    input=patch,
                    capture_output=True,
                    check=True,
                )
                .stdout.decode()
                .splitlines()
            )
            paths = [parts[2] for line in parsed if len(parts := line.split("\t")) == 3]
            description = {
                "title": pr_title(verdict),
                "body": pr_body(
                    verdict,
                    {"html_url": run_url, "status": "in_progress"},
                    context["CANDIDATE_SHA"],
                    args.base_sha,
                    changed_paths=paths,
                    fingerprint=context["FINGERPRINT"],
                    fresh_execution=bool(args.live),
                    publisher_verdict=os.environ.get("VERDICT_SHA256"),
                ),
            }
        with open(args.github_output, "a") as f:
            f.write(f"unit={states['unit']}\ngate={states['gate']}\nverdict_sha256={digest}\n")
            if description is not None:
                f.write("pr_description=" + json.dumps(description) + "\n")
    print(json.dumps({"verdict": verdict["verdict"], "verdict_sha256": digest, **states,
                      **({"mode": verdict["mode"]} if "mode" in verdict else {}),
                      "blocking_reasons": verdict["blocking_reasons"]}, indent=2))  # fmt: skip
    return 0 if verdict["verdict"] == "ACCEPT" else 1


if __name__ == "__main__":
    sys.exit(main())
