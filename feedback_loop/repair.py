"""Repair runtime: one bounded attempt with six fixed tools (plan D4 as amended by audit).

Direct Anthropic Client SDK, `claude-opus-5-5` at effort high, no fallback model, no Claude
Code CLI, built-in tools or MCP. The model sees only the sanitised DEV repair context and
the outputs of these trusted host handlers:

    read_incident  read_file  write_file  run_tool  run_dev_checks  submit

Candidate edits land in a scratch copy, never in the agent root. Candidate code runs only
through `ToolSandbox`. The attempt is bounded by steps and wall time, not by cost, and
keeps per-call usage, progress events and a hash of the message history after every step.

    python -E -s -m feedback_loop.repair <context.json> <out_dir>   (launched by
    scripts/repair_attempt.py with a clean environment, key on stdin only)
"""

import difflib
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

from feedback_loop import NO_KEY, oracle
from feedback_loop.sandbox import (
    AGENT_FILES,
    CANDIDATE_FILES,
    DATA_FILES,
    HARNESS,
    REVIEWED_TESTS,
    SandboxError,
    ToolSandbox,
    agent_source_hash,
    prompt_literal,
    regression_path,
)

ROOT = Path(__file__).resolve().parent.parent
ANTHROPIC_URL = "https://api.anthropic.com"
CA_BUNDLE = "/opt/homebrew/etc/openssl@3/cert.pem"
REPAIR = {
    "model": "claude-opus-5-5",
    "effort": "high",
    "max_tokens": 16000,
    "timeout_s": 600.0,
    "max_retries": 0,
    "max_steps": 80,
    "wall_s": 45 * 60,
}
MAX_FILE_BYTES = 200_000
DEV_CASES = {c["case_id"] for c in oracle.CASES["cases"] if c["split"] == "dev"}
CONTEXT_KEYS = {
    "incident_id",
    "label",
    "base_sha",
    "agent_source_hash",
    "request",
    "evidence",
    "prior_attempts",
}
PROTECTED_GATE = "not_evaluated_here"  # coarse signal only, the trusted CI grader owns it

SYSTEM = """You repair a travel agent's tool code after an evaluation incident.
Use only the provided tools. Read the incident, read the agent files, and find the root cause.
Fix it with the smallest change to agent/tools.py or agent/prompt.py.
agent/prompt.py must stay exactly one assignment SYSTEM_PROMPT = "<string literal>".
The four tool names and their input schemas must not change.
Write one pytest regression test at the path the incident gives, importing only from agent.
It must fail on the base code and pass on your fix.
Call run_dev_checks, then submit with a short summary of the cause and the change."""


def _obj(props: dict, required: list) -> dict:
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


_STR = {"type": "string"}
TOOLS = [
    {
        "name": "read_incident",
        "description": "Read the sanitised DEV incident packet.",
        "input_schema": _obj({}, []),
    },
    {
        "name": "read_file",
        "description": "Read one allowlisted repository file.",
        "input_schema": _obj({"path": _STR}, ["path"]),
    },
    {
        "name": "write_file",
        "description": "Replace agent/tools.py, agent/prompt.py or the "
        "incident regression test in the candidate copy.",
        "input_schema": _obj({"path": _STR, "content": _STR}, ["path", "content"]),
    },
    {
        "name": "run_tool",
        "description": "Call one agent tool on base or candidate code in the sandbox.",
        "input_schema": _obj(
            {
                "source": {"type": "string", "enum": ["base", "candidate"]},
                "name": _STR,
                "arguments": {"type": "object"},
            },
            ["source", "name", "arguments"],
        ),
    },
    {
        "name": "run_dev_checks",
        "description": "Run unit tests, the regression test on base and "
        "candidate, and the DEV tool reproducers.",
        "input_schema": _obj({}, []),
    },
    {
        "name": "submit",
        "description": "End the attempt with a change summary.",
        "input_schema": _obj({"summary": _STR}, ["summary"]),
    },
]


class ToolError(Exception):
    pass


def validate_context(context: dict) -> dict:
    """DEV-only, allowlisted keys. Held-out or unknown cases never reach the model."""
    if not isinstance(context, dict) or set(context) - CONTEXT_KEYS:
        raise ValueError("context_keys")
    regression_path(context.get("incident_id"))
    case = (context.get("request") or {}).get("case_id")
    cases = {case} | {e.get("case_id") for e in context.get("evidence") or []}
    if not cases <= DEV_CASES:
        raise ValueError("context_not_dev")
    if len(json.dumps(context)) > 50_000:
        raise ValueError("context_too_large")
    return context


def _relpath(path) -> str:
    if not isinstance(path, str) or "\\" in path or "\0" in path or path.startswith("/"):
        raise ToolError("path_refused")
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ToolError("path_refused")
    return path


class RepairSession:
    def __init__(self, context: dict, out_dir, base_root=ROOT, sandbox_cls=ToolSandbox):
        self.context = validate_context(context)
        self.incident_id = context["incident_id"]
        self.base_root = Path(base_root).resolve()
        self.out_dir = Path(out_dir).resolve()
        self.candidate = self.out_dir / "candidate"
        if self.candidate.exists():
            raise ValueError("out_dir_in_use")
        for name in AGENT_FILES:
            dst = self.candidate / "agent" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.base_root / "agent" / name, dst, follow_symlinks=False)
        self.regression = regression_path(self.incident_id)
        self.writable = set(CANDIDATE_FILES) | {self.regression}
        self.readable = (
            {f"agent/{n}" for n in AGENT_FILES}
            | {f"data/{n}" for n in DATA_FILES}
            | {f"harness/toolbox/{n}" for n in REVIEWED_TESTS}
            | {self.regression}
        )
        self.sandbox = sandbox_cls(self.base_root, self.candidate, self.incident_id)
        self.proposal = None

    # ------------------------------------------------------------ six tools

    def read_incident(self) -> dict:
        return {
            **self.context,
            "regression_test_path": self.regression,
            "writable_paths": sorted(self.writable),
        }

    def read_file(self, path) -> dict:
        path = _relpath(path)
        if path not in self.readable:
            raise ToolError("path_refused")
        if path in self.writable:
            target = self.candidate / path
        elif path.startswith("harness/"):
            target = HARNESS / path.removeprefix("harness/toolbox/")
        else:
            target = self.base_root / path
        if target.is_symlink():
            raise ToolError("path_refused")
        if not target.exists():
            return {"path": path, "exists": False}
        return {"path": path, "content": target.read_text()}

    def write_file(self, path, content) -> dict:
        path = _relpath(path)
        if path not in self.writable:
            raise ToolError("write_refused")
        if not isinstance(content, str) or len(content.encode()) > MAX_FILE_BYTES:
            raise ToolError("content_refused")
        if path == "agent/prompt.py":
            try:
                prompt_literal(content.encode())
            except SandboxError:
                raise ToolError("protected_shape_violation") from None
        target = self.candidate / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.parent.is_symlink() or target.is_symlink():
            raise ToolError("write_refused")
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "w") as f:
            f.write(content)
        return {"path": path, "bytes": len(content.encode())}

    def run_tool(self, source, name, arguments) -> dict:
        if source not in ("base", "candidate") or not isinstance(arguments, dict):
            raise ToolError("invalid_arguments")
        return {"source": source, "result": self.sandbox.run_tool(name, arguments, source)}

    def run_dev_checks(self) -> dict:
        try:
            self.sandbox.tool_schemas("candidate")
            schemas = "ok"
        except SandboxError as exc:
            schemas = exc.code
        reproducers = []
        for rec in oracle.REPRODUCERS["records"]:
            if rec["case_id"] not in DEV_CASES:
                continue
            rows = self.sandbox.run_tool(rec["tool"], rec["args"], "candidate")
            beyond = (
                oracle.beyond_truth(rec["tool"], rec["args"], rows)
                if isinstance(rows, list)
                else ["<tool_error>"]
            )
            reproducers.append(
                {
                    "case_id": rec["case_id"],
                    "tool": rec["tool"],
                    "args": rec["args"],
                    "beyond_truth": beyond,
                }
            )
        return {
            "candidate_schemas": schemas,
            "unit": self.sandbox.run_tests("candidate"),
            "regression_on_base": self.sandbox.run_tests("base", regression_only=True),
            "regression_on_candidate": self.sandbox.run_tests("candidate", regression_only=True),
            "dev_tool_reproducers": reproducers,
            "protected_gate": PROTECTED_GATE,
        }

    def submit(self, summary) -> dict:
        if not isinstance(summary, str) or not summary.strip():
            raise ToolError("summary_required")
        diff = []
        for rel in [*CANDIDATE_FILES, self.regression]:
            old = self.base_root / rel
            new = self.candidate / rel
            a = old.read_text().splitlines(keepends=True) if old.exists() else []
            b = new.read_text().splitlines(keepends=True) if new.exists() else []
            diff += difflib.unified_diff(a, b, f"a/{rel}" if a else "/dev/null", f"b/{rel}")
        if not diff:
            raise ToolError("empty_patch")
        patch = "".join(diff).encode()
        patch_path = self.out_dir / "proposal.patch"
        patch_path.write_bytes(patch)
        self.proposal = {
            "incident_id": self.incident_id,
            "base_sha": self.context.get("base_sha"),
            "agent_source_hash": agent_source_hash(self.base_root),
            "patch_sha256": hashlib.sha256(patch).hexdigest(),
            "patch_path": str(patch_path),
            "regression_test_path": self.regression,
            "summary": summary.strip()[:2000],
            "usage": None,  # filled by run()
        }
        return {"submitted": True, "patch_sha256": self.proposal["patch_sha256"]}

    def dispatch(self, name: str, args: dict):
        handlers = {
            "read_incident": self.read_incident,
            "read_file": self.read_file,
            "write_file": self.write_file,
            "run_tool": self.run_tool,
            "run_dev_checks": self.run_dev_checks,
            "submit": self.submit,
        }
        if name not in handlers:
            return {"error": "unknown_tool"}
        try:
            return handlers[name](**args)
        except ToolError as exc:
            return {"error": str(exc)}
        except TypeError:
            return {"error": "invalid_arguments"}
        except SandboxError as exc:
            return {"error": f"sandbox:{exc.code}"}

    # ------------------------------------------------------------ bounded loop

    def run(self, client, config=REPAIR, progress=None) -> dict:
        start = time.monotonic()
        messages = [
            {
                "role": "user",
                "content": f"Repair incident {self.incident_id}. Start with read_incident.",
            }
        ]
        usage, events, outcome = [], [], "step_limit"

        def event(kind, **fields):
            events.append({"t": round(time.monotonic() - start, 3), "event": kind, **fields})
            if progress:
                progress(events[-1])

        client = client.with_options(max_retries=config["max_retries"], timeout=config["timeout_s"])
        try:
            for step in range(config["max_steps"]):
                if time.monotonic() - start > config["wall_s"]:
                    outcome = "wall_limit"
                    break
                event("llm_call_started", step=step)
                try:
                    response = client.messages.create(
                        model=config["model"],
                        max_tokens=config["max_tokens"],
                        system=SYSTEM,
                        tools=TOOLS,
                        messages=messages,
                        output_config={"effort": config["effort"]},
                    )
                except Exception as exc:  # noqa: BLE001  provider error: blocked, never pass
                    outcome = f"provider_error:{type(exc).__name__}"
                    break
                u = response.usage
                usage.append(
                    {
                        "step": step,
                        "model": response.model,
                        "input_tokens": u.input_tokens,
                        "output_tokens": u.output_tokens,
                        "cache_read_input_tokens": u.cache_read_input_tokens,
                        "cache_creation_input_tokens": u.cache_creation_input_tokens,
                    }
                )
                if response.model != config["model"]:
                    outcome = "model_mismatch"
                    break
                content = [b.model_dump(exclude_none=True) for b in response.content]
                messages.append({"role": "assistant", "content": content})
                if response.stop_reason != "tool_use":
                    outcome = f"stopped_without_submit:{response.stop_reason}"
                    break
                results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    event("tool_call_started", step=step, tool=block.name)
                    result = self.dispatch(block.name, block.input or {})
                    event(
                        "tool_call_finished",
                        step=step,
                        tool=block.name,
                        error=result.get("error") if isinstance(result, dict) else None,
                    )
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                    if self.proposal:  # set only by a successful submit: the patch is frozen
                        break
                messages.append({"role": "user", "content": results})
                event(
                    "history",
                    step=step,
                    sha256=hashlib.sha256(
                        json.dumps(messages, sort_keys=True).encode()
                    ).hexdigest(),
                )
                if self.proposal:
                    outcome = "submitted"
                    break
        finally:
            self.sandbox.close()
        if self.proposal:
            self.proposal["usage"] = usage
        return {
            "incident_id": self.incident_id,
            "outcome": outcome,
            "proposal": self.proposal,
            "steps": len(usage),
            "usage": usage,
            "progress": events,
            "wall_s": round(time.monotonic() - start, 3),
            "protected_gate": PROTECTED_GATE,
        }


# ------------------------------------------------------------ artifact contract
# attempt.json and progress.jsonl are durable, so model-influenced strings never reach them
# raw: technical fields must match a fixed shape or enum (else "other"/None) and the one
# free-text field, the summary, goes through privacy.sanitise_payload, failing closed.
EVENTS = {"llm_call_started", "tool_call_started", "tool_call_finished", "history"}
TOOL_NAMES = {t["name"] for t in TOOLS}
ERROR_CODES = {
    "unknown_tool", "invalid_arguments", "path_refused", "write_refused", "content_refused",
    "protected_shape_violation", "summary_required", "empty_patch", "docker_unavailable",
    "docker_run_failed", "invalid_incident_id", "invalid_source", "no_candidate", "no_incident",
    "schema_export_failed", "schema_export_timeout", "missing", "not_regular_file",
}  # fmt: skip
STOP_REASONS = {"end_turn", "max_tokens", "stop_sequence", "pause_turn", "refusal"}
USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens",
              "cache_creation_input_tokens")  # fmt: skip
_SHA1, _SHA256 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")
_CLASS = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")


def _count(v):
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _hex(pattern, v):
    return v if isinstance(v, str) and pattern.fullmatch(v) else None


def _error(v):
    if v is None:
        return None
    text = str(v)
    prefix = "sandbox:" if text.startswith("sandbox:") else ""
    code = text.removeprefix(prefix).split(":")[0]  # suffixes (file names) are dropped
    return prefix + code if code in ERROR_CODES else "other"


def artifact_event(e: dict) -> dict:
    out = {"t": e.get("t") if isinstance(e.get("t"), int | float) else None,
           "event": e.get("event") if e.get("event") in EVENTS else "other"}  # fmt: skip
    if "step" in e:
        out["step"] = _count(e["step"])
    if "tool" in e:
        out["tool"] = e["tool"] if e["tool"] in TOOL_NAMES else "other"
    if "error" in e:
        out["error"] = _error(e["error"])
    if "sha256" in e:
        out["sha256"] = _hex(_SHA256, e["sha256"])
    return out


def _outcome(v) -> str:
    kind, _, detail = str(v).partition(":")
    ok = v in ("submitted", "step_limit", "wall_limit", "model_mismatch") or (
        (kind == "provider_error" and _CLASS.fullmatch(detail))
        or (kind == "stopped_without_submit" and detail in STOP_REASONS)
    )
    return str(v) if ok else "other"


def _usage(rows) -> list:
    return [{"step": _count(r.get("step")),
             "model": r.get("model") if r.get("model") == REPAIR["model"] else "other",
             **{k: _count(r.get(k)) for k in USAGE_KEYS}}
            for r in rows if isinstance(r, dict)]  # fmt: skip


def _summary(text) -> str:
    from feedback_loop import privacy  # loaded only when an attempt is written

    try:
        return privacy.sanitise_payload({"summary": str(text)[:2000]})["summary"]
    except privacy.PrivacyError:
        return "[withheld: privacy check failed]"  # fail closed, never the raw text


def artifact_record(result: dict, out_dir) -> dict:
    """The durable attempt.json. Paths are rebuilt from the trusted out_dir, not echoed."""
    incident = result.get("incident_id")
    regression_path(incident)  # raises on anything but I-NNNN
    p = result.get("proposal")
    patch_path = str(Path(out_dir).resolve() / "proposal.patch")
    proposal = p and {
        "incident_id": incident,
        "base_sha": _hex(_SHA1, p.get("base_sha")),
        "agent_source_hash": _hex(_SHA256, p.get("agent_source_hash")),
        "patch_sha256": _hex(_SHA256, p.get("patch_sha256")),
        "patch_path": patch_path if p.get("patch_path") == patch_path else None,
        "regression_test_path": regression_path(incident),
        "summary": _summary(p.get("summary", "")),
        "usage": _usage(p.get("usage") or []),
    }
    return {
        "incident_id": incident,
        "outcome": _outcome(result.get("outcome")),
        "proposal": proposal,
        "steps": _count(result.get("steps")),
        "usage": _usage(result.get("usage") or []),
        "progress": [
            artifact_event(e) for e in result.get("progress") or [] if isinstance(e, dict)
        ],
        "wall_s": result.get("wall_s") if isinstance(result.get("wall_s"), int | float) else None,
        "protected_gate": PROTECTED_GATE,
    }


def control_context(incident_id: str = "I-9002") -> dict:
    """CONTROL fixture, not a live failure: the frozen G16 `tool_reproducer` record."""
    rec = next(r for r in oracle.REPRODUCERS["records"] if r["case_id"] == "G16")
    case = next(c for c in oracle.CASES["cases"] if c["case_id"] == "G16")
    return {
        "incident_id": incident_id,
        "label": "CONTROL tool_reproducer fixture, not an observed agent failure",
        "base_sha": None,
        "agent_source_hash": agent_source_hash(ROOT),
        "request": {"case_id": "G16", "user_text": case["turns"][0]},
        "evidence": [
            {
                "case_id": "G16",
                "tool": rec["tool"],
                "args": rec["args"],
                "observed": rec["observed"],
                "beyond_truth": oracle.beyond_truth(rec["tool"], rec["args"], rec["observed"]),
            }
        ],
        "prior_attempts": [],
    }


def main(argv=None) -> int:
    """Child entry point. The parent built this environment from nothing."""
    import anthropic

    context_path, out_dir = (argv or sys.argv[1:])[:2]
    # The package init replaced any inherited ANTHROPIC_* with a placeholder, so the key
    # arrives on stdin only: never argv, never this process's environment or its children.
    os.environ.pop("ANTHROPIC_API_KEY", None)
    key = sys.stdin.readline().strip()
    env_names = sorted(os.environ)
    if not key or key == NO_KEY:  # the seed placeholder must never reach the network
        print(
            json.dumps(
                {
                    "outcome": "blocked:no_key",
                    "env_names": env_names,
                    "source": str(Path(__file__).resolve()),
                }
            )
        )
        return 2
    client = anthropic.Anthropic(
        api_key=key, base_url=ANTHROPIC_URL, max_retries=0, timeout=REPAIR["timeout_s"]
    )
    del key
    session = RepairSession(json.loads(Path(context_path).read_text()), out_dir)
    log = Path(out_dir, "progress.jsonl").open("a")

    def progress(e):  # typed fields only, never content
        log.write(json.dumps(artifact_event(e)) + "\n")
        log.flush()

    result = artifact_record(session.run(client, progress=progress), out_dir)
    log.close()
    result["env_names"] = [n for n in env_names if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n)]
    Path(out_dir, "attempt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("incident_id", "outcome", "steps", "wall_s")}))
    return 0 if result["outcome"] == "submitted" else 1


if __name__ == "__main__":
    sys.exit(main())
