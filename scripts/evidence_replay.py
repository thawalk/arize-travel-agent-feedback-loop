"""Trusted cached-evidence regrade: grade the SAME captured candidate turns of an earlier
trusted `feedback-loop` run under the CURRENT kernel and frozen reference, with no model call.

Used only by `grade_candidate.py --replay-run-id N --source-candidate-sha SHA` in the main
workflow. Everything here is a gate. Anything missing, tampered or incompatible is a
`replay_*` blocking reason (status `error`), never a fallback to sampling:
- the source run is a completed `feedback-loop.yml` workflow_dispatch on main of this repo,
  its head is an ancestor of current main and equals the source verdict's base,
- its one staff artifact is in size bounds, matches the API digest and holds exactly the
  sealed verdict, its repair view and the evidence sidecar (each read within a cap),
- the source candidate SHA carries the bot's statuses for that exact run URL with the
  states the source verdict implies, has the source base as a direct parent, and its diff
  from that base is the source patch, which must also be the current candidate's patch,
- everything that produced the observations (agent, data, cases, toolbox, sandbox, lock
  file, the extractor and completion protocol, the host runner) is unchanged, so only
  evaluator code may differ,
- every planned (case, repeat, turn) has exactly one turn line whose raw hashes verify.
  A reply masked by the recorder may be restored only from public catalogue and that
  row's own tool-result strings, and only on a unique exact match of its recorded hash.
The cached extractor regrades recorded facts. It is not a fresh model answering the current
request: the content sent with each stage was never recorded, so no claim is made that the
current kernel's request is the one the model answered. Prompts, schemas and stage order are
checked, a stage the current kernel would request that was never recorded blocks, every
accepted completion's merged data must stay hash-identical to the source, and a completion
whose final status differs from the source's blocks, so a rejected completion never becomes
newly accepted.
"""

import ast
import base64
import copy
import io
import itertools
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path

import report_repair_proposal as rrp

from feedback_loop import candidate_grade as cg
from feedback_loop import grounding

MODE = "cached_evidence"
MAX_EVIDENCE = 8 * 1024 * 1024  # the sidecar of a 13-case run is about 0.25 MiB
MAX_LINES = 1000
MAX_PLACEHOLDERS = 2  # restored per reply, each from the public pool
MAX_POOL = 4000
_PLACEHOLDER = re.compile(r"<[A-Z_]+>")
TURN_KEYS = frozenset({
    "schema", "kind", "case_id", "repeat", "turn_index", "data_exact", "capture_failed",
    "context_sha256", "reply_sha256", "tool_calls_sha256", "context", "reply", "tool_calls",
    "stages", "effective"})  # fmt: skip
STAGE_KEYS = frozenset({"stage", "status", "model", "usage", "completion", "errors",
                        "data_sha256", "data"})  # fmt: skip
# What produced the source observations. Any byte change here makes replay incompatible.
EXECUTION_PATHS = ("agent", "data", "evals/v1_cases.json", "harness/toolbox",
                   "feedback_loop/sandbox.py", "uv.lock")  # fmt: skip
# Top-level definitions, compared as ASTs, that shaped a provider request or a tool call.
PROTOCOL = {
    "feedback_loop/grounding.py": (
        "EXTRACTOR", "_obj", "_nullable", "_S", "_B", "_N", "_QUOTE", "CLAIM_SCHEMA", "_REF",
        "EXTRACTION_SCHEMA", "EXTRACTOR_PROMPT", "COMPLETION_SCHEMA", "COMPLETION_LIMIT",
        "COMPLETION_PROMPT", "completion_eligible", "merge_completion", "conversation",
        "Extraction", "Extractor"),
    "feedback_loop/candidate_grade.py": (
        "MAX_LLM_CALLS", "tool_calls", "host_runner", "RecordingExtractor"),
    "scripts/grade_candidate.py": ("ANTHROPIC_URL", "live_factories"),
}  # fmt: skip


class ReplayIncompatible(RuntimeError):
    """A replayed turn does not match its evidence. validate() reports the code as
    sandbox_or_runner_error:<code>, an infra error, never a grade."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _h(value) -> str:
    return cg.sha256(cg.canon(value))


# ---------------------------------------------------------------- source identity


def download(api, run_id: int, incident: str, nonce: str):
    """The run's one staff artifact, bounded and digest-checked like the report workflow,
    except that the digest is required here. Returns (artifact, zip bytes) or a reason."""
    name = f"staff-verdict-{incident}-{nonce}"
    arts = [a for a in api(f"repos/{rrp.REPO}/actions/runs/{run_id}/artifacts?per_page=100")
            ["artifacts"] if a.get("name") == name]  # fmt: skip
    if len(arts) != 1 or arts[0].get("expired"):
        return None, "replay_artifact_missing_or_ambiguous"
    art, size = arts[0], arts[0].get("size_in_bytes")
    if not (type(size) is int and 0 < size <= rrp.MAX_ZIP):
        return None, "replay_artifact_size_out_of_bounds"
    data = api(f"repos/{rrp.REPO}/actions/artifacts/{int(art['id'])}/zip", raw=True)
    if len(data) > rrp.MAX_ZIP or art.get("digest") != "sha256:" + cg.sha256(data):
        return None, "replay_artifact_digest_mismatch"
    return art, data


def read_members(zip_bytes: bytes) -> tuple[dict, dict, bytes]:
    """Sealed verdict and repair view through the report workflow's reader, then the
    evidence sidecar, which must be present here, read within its own cap."""
    verdict, repair = rrp.read_artifact(zip_bytes)
    member = f"{verdict['verdict_sha256']}.evidence.jsonl"
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        if member not in z.namelist():
            raise ValueError("replay_evidence_missing")
        if z.getinfo(member).file_size > MAX_EVIDENCE:
            raise ValueError("replay_evidence_too_large")
        with z.open(member) as f:
            raw = f.read(MAX_EVIDENCE + 1)
    if len(raw) > MAX_EVIDENCE:
        raise ValueError("replay_evidence_too_large")
    return verdict, repair, raw


def status_reasons(statuses: list, run_url: str, expected: dict) -> list[str]:
    """The bot's own unit and gate statuses on the source candidate, for this exact run URL,
    with the states the source verdict implies. Statuses from anyone else are ignored."""
    reasons = []
    for context, state in (("feedback-loop/unit", expected["unit"]),
                           ("feedback-loop/v1-gate", expected["gate"])):  # fmt: skip
        ours = [s for s in statuses if s.get("context") == context
                and (s.get("creator") or {}).get("login") == rrp.BOT
                and s.get("target_url") == run_url]  # fmt: skip
        if not ours or any(s.get("state") != state for s in ours):
            reasons.append(f"replay_source_status_unbound:{context.rsplit('/', 1)[-1]}")
    return reasons


def fetch_sha(root: Path, sha: str) -> bool:
    """Fetch one commit and its parents as objects, token in the child env only."""
    token = os.environ.get("GH_TOKEN", "")
    auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_COUNT": "1",
           "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
           "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {auth}"}  # fmt: skip
    subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True)
    done = subprocess.run(["git", "-C", str(root), "fetch", "-q", "--no-tags", "--depth=2",
                           f"https://github.com/{rrp.REPO}.git", sha],
                          env=env, capture_output=True, check=False, timeout=120)  # fmt: skip
    return done.returncode == 0


def _git(root: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)


def tree_listing(root: Path, rev: str) -> dict:
    out = _git(root, "ls-tree", "-r", "--full-tree", rev, "--", *EXECUTION_PATHS).stdout
    return dict(line.split("\t", 1)[::-1] for line in out.decode().splitlines())


def protocol(read) -> dict:
    """{file: {name: sha256 of the AST dump}} of PROTOCOL. A missing one is None."""
    out = {}
    for path, names in PROTOCOL.items():
        source = read(path)
        nodes = {}
        for node in ast.parse(source).body if source is not None else []:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                nodes[node.name] = node
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for t in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    nodes[getattr(t, "id", None)] = node
        out[path] = {n: cg.sha256(ast.dump(nodes[n])) if n in nodes else None for n in names}
    return out


def code_reasons(src: Path, source_base: str, current: Path, current_sha: str) -> list[str]:
    """Only evaluator code may differ between the source run's main and current main."""
    head = _git(current, "rev-parse", "HEAD").stdout.decode().strip()
    if head != current_sha or _git(current, "status", "--porcelain", "--", *EXECUTION_PATHS,
                                   *PROTOCOL).stdout.strip():  # fmt: skip
        return ["replay_current_checkout_not_main"]
    reasons = []
    old, new = tree_listing(src, source_base), tree_listing(current, current_sha)
    if not old or old != new:
        reasons.append("replay_execution_code_changed")

    def show(path):
        done = _git(src, "show", f"{source_base}:{path}")
        return done.stdout.decode() if done.returncode == 0 else None

    def disk(path):
        p = current / path
        return p.read_text() if p.is_file() else None

    before, after = protocol(show), protocol(disk)
    if before != after or any(v is None for f in after.values() for v in f.values()):
        reasons.append("replay_model_protocol_changed")
    return reasons


def candidate_chain(src: Path, body: dict, source_sha: str, patch: bytes) -> list[str]:
    """Source candidate = source base + the source patch, and the current patch is the same."""
    from feedback_loop.publisher import base_is_direct_parent

    if not base_is_direct_parent(src, body["base_sha"], source_sha):
        return ["replay_source_candidate_parent_is_not_source_base"]
    diff = _git(src, "diff", "--binary", "--full-index", body["base_sha"], source_sha)
    reasons = []
    if diff.returncode != 0 or cg.sha256(diff.stdout) != body["patch_sha256"]:
        reasons.append("replay_source_candidate_patch_differs")
    if cg.sha256(patch) != body["patch_sha256"]:
        reasons.append("replay_current_patch_differs")
    return reasons


# ---------------------------------------------------------------- evidence


def public_pool(tool_calls: list) -> list[str]:
    """Public catalogue strings and this row's own (hash-verified) tool-result strings,
    whole and as words. Nothing private, no labels."""
    strings = []

    def walk(v):
        if isinstance(v, str):
            strings.append(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    for name in ("hotels", "flights"):
        walk(json.loads((cg.ROOT / "data" / f"{name}.json").read_text()))
    for call in tool_calls:
        walk(call.get("result"))
    pool = {t for s in strings for t in (s, *s.split(), *re.findall(r"\w+", s)) if t}
    return sorted(pool)


def restore_reply(masked, digest: str, tool_calls: list):
    """(reply, candidates tried) when exactly one public fill of the placeholders hashes to
    the recorded raw reply, else (None, tried)."""
    if not isinstance(masked, str):
        return None, 0
    parts = _PLACEHOLDER.split(masked)
    holes = len(parts) - 1
    pool = public_pool(tool_calls)
    if not 0 < holes <= MAX_PLACEHOLDERS or len(pool) > MAX_POOL:
        return None, 0
    found, tried = set(), 0  # distinct texts: two fills spelling one text are one match
    for fill in itertools.product(pool, repeat=holes):
        tried += 1
        text = parts[0] + "".join(f + p for f, p in zip(fill, parts[1:], strict=True))
        if _h(text) == digest:
            found.add(text)
    return (found.pop() if len(found) == 1 else None), tried


def _stage_ok(stage: dict) -> bool:
    return (isinstance(stage, dict) and set(stage) == STAGE_KEYS
            and stage["data_sha256"] == _h(stage["data"]))  # fmt: skip


def verify_evidence(raw: bytes, inv: dict) -> tuple[list[str], dict, list]:
    """(reasons, {(case, repeat, turn): row with raw reply and tool calls}, restorations)."""
    try:
        lines = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    except (UnicodeDecodeError, ValueError):
        return ["replay_evidence_unparsable"], {}, []
    if len(lines) > MAX_LINES:
        return ["replay_evidence_too_many_lines"], {}, []
    cases = {c["case_id"]: c for c in grounding.oracle.CASES["cases"]}
    planned = {(c, r, t) for c, v in inv.items() for r in cg.REPEAT_IDS for t in range(v["turns"])}
    rows, reasons = {}, []
    for line in lines:
        if not isinstance(line, dict) or line.get("kind") != "turn" or set(line) != TURN_KEYS \
                or line.get("schema") != cg.EVIDENCE_SCHEMA:  # fmt: skip
            reasons.append("replay_evidence_line_not_a_turn")
            continue
        key = (line["case_id"], line["repeat"], line["turn_index"])
        if not isinstance(key[0], str) or any(type(k) is not int for k in key[1:]):
            reasons.append("replay_evidence_line_not_a_turn")
            continue
        if key in rows:
            reasons.append("replay_evidence_duplicate_turn")
        rows[key] = line
    if set(rows) != planned:
        reasons.append("replay_evidence_incomplete_inventory")
    if reasons:
        return sorted(set(reasons)), {}, []
    out, restored = {}, []
    for case_id, repeat, turn in sorted(planned):
        row, key = rows[(case_id, repeat, turn)], f"{case_id}:{repeat}:{turn}"
        calls = row["tool_calls"]
        if any((case_id, repeat, i) not in out for i in range(turn)):
            reasons.append(f"replay_evidence_unrecoverable:{key}")
            continue
        prior = [out[(case_id, repeat, i)]["reply"] for i in range(turn)]
        context = {"user_messages": cases[case_id]["turns"][: turn + 1], "prior_replies": prior}
        stages, eff = row["stages"], row["effective"]
        if (_h(context) != row["context_sha256"] or _h(calls) != row["tool_calls_sha256"]
                or not isinstance(stages, list) or not 0 < len(stages) <= 2
                or not all(_stage_ok(s) for s in stages)
                or not isinstance(eff, dict) or eff.get("data_sha256") != _h(eff.get("data"))
                or row["capture_failed"]):  # fmt: skip
            reasons.append(f"replay_evidence_hash_mismatch:{key}")
            continue
        reply = row["reply"]
        if _h(reply) != row["reply_sha256"]:
            reply, tried = restore_reply(reply, row["reply_sha256"], calls)
            if reply is None:
                reasons.append(f"replay_evidence_unrecoverable:{key}")
                continue
            restored.append({"case_id": case_id, "repeat": repeat, "turn_index": turn,
                             "reply_sha256": row["reply_sha256"], "candidates_tried": tried,
                             "source": "public_catalogue_or_row_tool_result"})  # fmt: skip
        elif not row["data_exact"]:
            reasons.append(f"replay_evidence_hash_mismatch:{key}")
            continue
        out[(case_id, repeat, turn)] = {**row, "reply": reply}
    return sorted(set(reasons)), (out if not reasons else {}), restored


# ---------------------------------------------------------------- cached factories


class CachedExtractor(grounding.Extractor):
    """The real Extractor protocol under the current kernel, every provider stage served
    from the recorded answers. No client exists, so a provider call is impossible. A served
    completion only replays when its final status equals the source's effective status."""

    def __init__(self, rows: dict):
        super().__init__(client=None)
        self.rows, self.queue, self.stages, self.changed = rows, [], [], []

    def __call__(self, reply, user_messages, prior_replies=()):
        if not self.queue:
            raise ReplayIncompatible("replay_turn_order")
        key = self.queue.pop(0)
        row = self.rows[key]
        context = {"user_messages": user_messages, "prior_replies": list(prior_replies)}
        if _h(reply) != row["reply_sha256"] or _h(context) != row["context_sha256"]:
            raise ReplayIncompatible("replay_identity_mismatch")
        self._pending = list(row["stages"])
        result = super().__call__(reply, user_messages, list(prior_replies))
        if self._pending:
            raise ReplayIncompatible("replay_extraction_path_changed")
        eff = row["effective"]
        if len(row["stages"]) > 1 and result.status != eff["status"]:
            # The completion's input (the uncovered spans) is kernel-derived and was not
            # recorded, so its recorded answer is reused only for the same final outcome.
            raise ReplayIncompatible("replay_completion_status_changed")
        if result.status == eff["status"] == "ok" and _h(result.data) != eff["data_sha256"]:
            raise ReplayIncompatible("replay_completion_merge_differs")
        if result.status != eff["status"]:
            case_id, repeat, turn = key
            self.changed.append(
                {
                    "case_id": case_id,
                    "repeat": repeat,
                    "turn_index": turn,
                    "source_status": eff["status"],
                    "status": result.status,
                }
            )
        return result

    def _request(self, system, schema, content, validate_schema=None):
        if not self._pending:
            raise ReplayIncompatible("replay_extraction_path_changed")
        stage = self._pending.pop(0)
        initial = stage["stage"] == "initial"
        expected = ((grounding.EXTRACTOR_PROMPT, grounding.EXTRACTION_SCHEMA, None) if initial
                    else (grounding.COMPLETION_PROMPT, grounding.COMPLETION_SCHEMA,
                          grounding.COMPLETION_SCHEMA))  # fmt: skip
        if (system, schema, validate_schema) != expected:
            raise ReplayIncompatible("replay_extraction_path_changed")
        if stage["data"] is not None and stage["model"] != grounding.EXTRACTOR["model"]:
            raise ReplayIncompatible("replay_extractor_model_differs")
        # The provider-level result: parsed data was "ok" before __call__ validated it.
        status = "ok" if stage["data"] is not None else stage["status"]
        return grounding.Extraction(status, data=copy.deepcopy(stage["data"]),
                                    errors=[] if status == "ok" else list(stage["errors"]),
                                    model=stage["model"], usage=stage["usage"])  # fmt: skip


def cached_factories(rows: dict):
    """(runner_factory, extract) serving each case's repeats 1..3 in order from evidence.
    The runner reports zero usage because it makes no call."""
    extract, served = CachedExtractor(rows), {}

    def runner_factory(sandbox):
        def run_case(case):
            cid = case["case_id"]
            served[cid] = served.get(cid, 0) + 1
            keys = [(cid, served[cid], i) for i in range(len(case["turns"]))]
            if extract.queue or any(k not in rows for k in keys):
                raise ReplayIncompatible("replay_turn_order")
            extract.queue = list(keys)
            return [{"reply": rows[k]["reply"], "tool_calls": copy.deepcopy(rows[k]["tool_calls"])}
                    for k in keys]  # fmt: skip

        return run_case, []

    return runner_factory, extract


# ---------------------------------------------------------------- orchestration


def prepare(*, run_id: str, source_sha: str, incident: str, target_case: str, base_sha: str,
            patch: bytes, expected_states, api=rrp.gh_api, fetch=fetch_sha, current=cg.ROOT,
            workdir: Path) -> dict:  # fmt: skip
    """{"reasons", "provenance", "runner_factory", "extract"}. Factories are None unless
    every check passed. Nothing here calls a model or writes outside `workdir`."""
    out = {"reasons": [], "provenance": {"mode": MODE, "source_run_id": run_id,
                                         "source_candidate_sha": source_sha,
                                         "new_model_calls": 0},
           "runner_factory": None, "extract": None}  # fmt: skip

    def refuse(*why):
        out["reasons"] = sorted(set(why))
        return out

    if not re.fullmatch(r"[0-9]{1,20}", run_id or "") or not cg._SHA1.fullmatch(source_sha or ""):
        return refuse("replay_input_invalid")
    run = api(f"repos/{rrp.REPO}/actions/runs/{int(run_id)}")
    if bad := rrp.run_reasons(run, int(run_id)):
        return refuse(*(f"replay_{r}" for r in bad))
    if run.get("conclusion") != "success":
        return refuse("replay_run_not_successful")
    run_incident, nonce = rrp.TITLE.fullmatch(run["display_title"]).groups()
    if run_incident != incident:
        return refuse("replay_run_incident_differs")
    art, data = download(api, int(run_id), incident, nonce)
    if art is None:
        return refuse(data)
    try:
        verdict, repair, raw = read_members(data)
    except (ValueError, KeyError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        reason = str(exc)
        return refuse(reason if reason.startswith(("replay_", "artifact_")) else
                      "replay_artifact_unreadable")  # fmt: skip
    body = cg.unsealed(verdict, "verdict_sha256", "candidate_verdict")
    if body is None or repair != cg.repair_view(verdict):
        return refuse("replay_source_verdict_seal_invalid")
    reasons = []
    if "mode" in body or "provenance" in body:
        reasons.append("replay_source_not_a_fresh_run")
    if body.get("base_sha") != run.get("head_sha"):
        reasons.append("replay_source_base_is_not_run_head")
    if body.get("incident_id") != incident or body.get("target_case") != target_case:
        reasons.append("replay_source_incident_or_target_differs")
    if body.get("grade_version") != cg.GRADE_VERSION or body.get("cases_sha256") != cg.CASES_SHA256:
        reasons.append("replay_source_grade_version_differs")
    compare = api(f"repos/{rrp.REPO}/compare/{run.get('head_sha')}...{base_sha}")
    if compare.get("status") not in ("identical", "ahead"):
        reasons.append("replay_source_head_not_on_current_main")
    run_url = f"https://github.com/{rrp.REPO}/actions/runs/{int(run_id)}"
    statuses = api(f"repos/{rrp.REPO}/commits/{source_sha}/statuses?per_page=100")
    reasons += status_reasons(statuses, run_url, expected_states(verdict))
    src = workdir / "source"
    if not fetch(src, source_sha):
        return refuse(*reasons, "replay_source_candidate_unfetchable")
    reasons += candidate_chain(src, body, source_sha, patch)
    reasons += code_reasons(src, body["base_sha"], current, base_sha)
    inv = cg.inventory(current)
    why, rows, restored = verify_evidence(raw, inv)
    reasons += why
    out["provenance"].update({
        "source_run_url": run_url,
        "source_workflow_id": run.get("workflow_id"),
        "source_nonce": nonce,
        "source_head_sha": run.get("head_sha"),
        "source_base_sha": body.get("base_sha"),
        "source_patch_sha256": body.get("patch_sha256"),
        "source_verdict_sha256": verdict["verdict_sha256"],
        "source_verdict": body.get("verdict"),
        "source_blocking_reasons": body.get("blocking_reasons"),
        "source_harness_sha256": body.get("harness_sha256"),
        "source_rubric_sha256": (body.get("frozen_grader") or {}).get("rubric_sha256"),
        "source_artifact_digest": art.get("digest"),
        "source_evidence_sha256": cg.sha256(raw),
        "source_agent_usage": body.get("usage"),
        "source_extractor_receipts": [
            {"case_id": k[0], "repeat": k[1], "turn_index": k[2],
             "stages": [{"stage": s["stage"], "model": s["model"], "usage": s["usage"]}
                        for s in r["stages"]]} for k, r in sorted(rows.items())],
        "evidence_turns": len(rows),
        "restored_replies": restored,
        "current_main_sha": base_sha,
        "current_rubric_sha256": grounding.contract()["contract_sha256"],
    })  # fmt: skip
    if reasons:
        return refuse(*reasons)
    out["runner_factory"], out["extract"] = cached_factories(rows)
    # The same list object: filled while validate() grades, before it seals the verdict.
    out["provenance"]["revalidation_status_changes"] = out["extract"].changed
    return out
