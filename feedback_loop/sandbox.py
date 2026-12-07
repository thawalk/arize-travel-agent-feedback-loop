"""Candidate execution boundary (plan D5, integration contract v1 `ToolSandbox`).

Candidate tool code and every test run only in the `feedback-loop-toolbox` container:
no network, read-only root, non-root, no capabilities, bounded pids, memory, CPU and time.
Each call stages a fresh directory holding exactly the allowlisted files: base `agent/*.py`
with only the candidate's `agent/tools.py` and `agent/prompt.py` laid over it, base
`data/*.json`, the reviewed harness test and the one validated regression test.
Nothing else from the host is mounted: no .git, home, caches, Docker socket, secrets,
`evals/`, `feedback_loop/` (oracle and grader) or held-out material.

The host never imports candidate Python. The candidate prompt is read with `ast`, and
`run_agent` drives the trusted original `agent.loop` with candidate tools reached only
through `run_tool`.
"""

import ast
import contextlib
import hashlib
import json
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

IMAGE = "feedback-loop-toolbox:v1"
HARNESS = Path(__file__).resolve().parent.parent / "harness" / "toolbox"
TOOL_NAMES = ["search_flights", "search_hotels", "get_weather", "create_itinerary"]
AGENT_FILES = ["__init__.py", "api.py", "chat.py", "config.py", "loop.py", "prompt.py", "tools.py"]
CANDIDATE_FILES = ["agent/tools.py", "agent/prompt.py"]
DATA_FILES = ["hotels.json", "flights.json", "weather.json"]
REVIEWED_TESTS = ["test_agent_contract.py"]  # harness/toolbox, agent-facing, no case data
INCIDENT_ID = re.compile(r"^I-(\d{4})$")
SOURCES = ("base", "candidate")
DOCKER_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/var/empty"}  # CLI only
RUN_FLAGS = [
    "--network",
    "none",
    "--read-only",
    "--cap-drop",
    "ALL",
    "--security-opt",
    "no-new-privileges",
    "--user",
    "65534:65534",
    "--pids-limit",
    "64",
    "--memory",
    "512m",
    "--memory-swap",
    "512m",
    "--cpus",
    "1",
    "--tmpfs",
    "/tmp:rw,size=16m,noexec,nosuid,nodev",
    "--env",
    "PYTHONDONTWRITEBYTECODE=1",
    "--env",
    "PYTHON_DOTENV_DISABLED=1",
    "--workdir",
    "/work",
]
DIAG_LIMIT = 4000
_LOOP_LOCK = threading.Lock()


class SandboxError(Exception):
    """Infrastructure or protected-shape failure. Callers record it as blocked."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def regression_path(incident_id: str) -> str:
    """Fixed mapping I-0001 -> tests/regression/test_I_0001.py."""
    m = INCIDENT_ID.match(incident_id or "")
    if m is None:
        raise SandboxError("invalid_incident_id")
    return f"tests/regression/test_I_{m.group(1)}.py"


def _regular(path: Path) -> bytes:
    """Read a regular file, refusing symlinks anywhere below the resolved root."""
    if path.resolve() != path:
        raise SandboxError(f"not_regular_file:{path.name}")
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        raise SandboxError(f"missing:{path.name}") from None
    if not stat.S_ISREG(mode):
        raise SandboxError(f"not_regular_file:{path.name}")
    return path.read_bytes()


def agent_source_hash(root: Path) -> str:
    h = hashlib.sha256()
    for name in AGENT_FILES:
        digest = hashlib.sha256(_regular(root / "agent" / name)).hexdigest()
        h.update(f"agent/{name}\0{digest}\n".encode())
    return h.hexdigest()


def prompt_literal(source: bytes) -> str:
    """`SYSTEM_PROMPT = "<string>"` and nothing else, read without executing it."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        raise SandboxError("protected_shape_violation") from None
    body = tree.body
    ok = (
        len(body) == 1
        and isinstance(body[0], ast.Assign)
        and [getattr(t, "id", None) for t in body[0].targets] == ["SYSTEM_PROMPT"]
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    )
    if not ok:
        raise SandboxError("protected_shape_violation")
    return body[0].value.value


def _diag(text: str, stage: str) -> str:
    # ponytail: key-shaped and path masking plus a size bound only. The D7 NER pass
    # (privacy.sanitise_payload) is the storing caller's job before anything persists.
    text = text.replace(stage, "<stage>")
    text = re.sub(r"sk-ant-[A-Za-z0-9_\-]+", "<masked-key>", text)
    text = "".join(c if c.isprintable() or c in "\n\t" else "?" for c in text)
    return text[-DIAG_LIMIT:]


class ToolSandbox:
    """`base_root`: trusted checkout at the base SHA. `candidate_root`: scratch copy that
    may differ only in agent/tools.py, agent/prompt.py and the regression test."""

    def __init__(
        self,
        base_root,
        candidate_root=None,
        incident_id=None,
        image=IMAGE,
        call_timeout_s=30.0,
        test_timeout_s=120.0,
    ):
        self.base_root = Path(base_root).resolve()
        self.candidate_root = Path(candidate_root).resolve() if candidate_root else None
        self.regression = regression_path(incident_id) if incident_id else None
        self.image = image
        self.call_timeout_s = call_timeout_s
        self.test_timeout_s = test_timeout_s
        self.containers: list[str] = []  # every name this instance started, for close()

    # ------------------------------------------------------------ staging

    def _root(self, source: str) -> Path:
        if source not in SOURCES:
            raise SandboxError("invalid_source")
        if source == "candidate" and self.candidate_root is None:
            raise SandboxError("no_candidate")
        return self.base_root if source == "base" else self.candidate_root

    def _agent_file(self, source: str, name: str) -> bytes:
        rel = f"agent/{name}"
        root = self._root(source) if rel in CANDIDATE_FILES else self.base_root
        return _regular(root / rel)

    def _stage(self, source: str, tests: bool) -> Path:
        stage = Path(tempfile.mkdtemp(prefix="fl-toolbox-"))
        stage.chmod(0o755)
        files = {f"agent/{n}": self._agent_file(source, n) for n in AGENT_FILES}
        files |= {f"data/{n}": _regular(self.base_root / "data" / n) for n in DATA_FILES}
        if tests:
            files |= {f"tests/{n}": _regular(HARNESS / n) for n in REVIEWED_TESTS}
            if self.regression and self.candidate_root:
                regression = self.candidate_root / self.regression
                if regression.exists() or regression.is_symlink():
                    files[self.regression] = _regular(regression)
        for rel, data in files.items():
            path = stage / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.parent.chmod(0o755)
            path.write_bytes(data)
            path.chmod(0o644)
        return stage

    def _docker(self, source: str, argv: list[str], stdin: str, timeout: float, tests=False):
        stage = self._stage(source, tests)
        name = f"fl-toolbox-{uuid.uuid4().hex[:12]}"
        self.containers.append(name)
        cmd = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--name",
            name,
            *RUN_FLAGS,
            "-v",
            f"{stage}:/work:ro",
            "-v",
            f"{HARNESS}:/harness:ro",
            self.image,
            *argv,
        ]
        try:
            proc = subprocess.run(
                cmd, input=stdin, capture_output=True, text=True, timeout=timeout, env=DOCKER_ENV
            )
        except subprocess.TimeoutExpired:
            self._remove(name)
            return None, stage
        except FileNotFoundError:
            shutil.rmtree(stage, ignore_errors=True)
            raise SandboxError("docker_unavailable") from None
        if proc.returncode == 125 or "Unable to find image" in proc.stderr:
            shutil.rmtree(stage, ignore_errors=True)
            raise SandboxError("docker_run_failed")  # daemon or image problem: blocked
        return proc, stage

    def _remove(self, name: str) -> None:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, env=DOCKER_ENV)

    # ------------------------------------------------------------ contract v1

    def run_tool_lines(self, calls: list[dict], source="candidate") -> list[str]:
        """Raw `json.dumps(result)` strings, one per call. A timeout or crash becomes
        a tool error result, as agent/loop.py would see it."""
        stdin = "".join(
            json.dumps({"name": c["name"], "arguments": c["arguments"]}) + "\n" for c in calls
        )
        timeout = self.call_timeout_s * max(1, len(calls))
        proc, stage = self._docker(
            source, ["python", "-I", "/harness/tool_server.py", "call"], stdin, timeout
        )
        shutil.rmtree(stage, ignore_errors=True)
        if proc is None:
            return [json.dumps({"error": "tool_timeout"})] * len(calls)
        lines = proc.stdout.splitlines()
        out = []
        for i in range(len(calls)):
            try:
                reply = json.loads(lines[i])
            except (IndexError, ValueError):
                reply = {"ok": False, "error": "tool_crashed"}
            ok = reply.get("ok") is True and isinstance(reply.get("result"), str)
            out.append(reply["result"] if ok else json.dumps({"error": reply.get("error")}))
        return out

    def run_tool(self, name: str, arguments: dict, source="candidate"):
        line = self.run_tool_lines([{"name": name, "arguments": arguments}], source)[0]
        try:
            return json.loads(line)
        except ValueError:
            return {"error": "tool_result_not_json"}

    def tool_schemas(self, source="candidate") -> list[dict]:
        proc, stage = self._docker(
            source, ["python", "-I", "/harness/tool_server.py", "schemas"], "", self.call_timeout_s
        )
        shutil.rmtree(stage, ignore_errors=True)
        if proc is None:
            raise SandboxError("schema_export_timeout")
        try:
            reply = json.loads(proc.stdout.splitlines()[0])
        except (IndexError, ValueError):
            raise SandboxError("schema_export_failed") from None
        if reply.get("ok") is not True:
            raise SandboxError("protected_shape_violation")
        return reply["tools"]

    def prompt(self, source="candidate") -> str:
        return prompt_literal(self._agent_file(source, "prompt.py"))

    def run_tests(self, source="candidate", regression_only=False) -> dict:
        """Supporting evidence only: candidate code shares the pytest process and can
        forge its own exit status, so the host oracle stays the authority."""
        if regression_only and not (self.regression and self.candidate_root):
            raise SandboxError("no_incident")
        targets = [self.regression] if regression_only else ["tests"]
        if regression_only and not (self.candidate_root / self.regression).exists():
            return {
                "source": source,
                "targets": targets,
                "status": "missing",
                "exit_code": None,
                "passed": 0,
                "failed": 0,
                "diagnostics": "",
                "authority": "supporting_only",
            }
        argv = [
            "python",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--rootdir",
            "/work",
            "-o",
            "pythonpath=/work",
            *targets,
        ]
        proc, stage = self._docker(source, argv, "", self.test_timeout_s, tests=True)
        shutil.rmtree(stage, ignore_errors=True)
        if proc is None:
            return {
                "source": source,
                "targets": targets,
                "status": "timeout",
                "exit_code": None,
                "passed": 0,
                "failed": 0,
                "diagnostics": "",
                "authority": "supporting_only",
            }
        text = proc.stdout + proc.stderr
        counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|error)", text)}
        status = {0: "passed", 1: "failed"}.get(proc.returncode, "error")
        return {
            "source": source,
            "targets": targets,
            "status": status,
            "exit_code": proc.returncode,
            "passed": counts.get("passed", 0),
            "failed": counts.get("failed", 0),
            "diagnostics": _diag(text, str(stage)),
            "authority": "supporting_only",
        }

    def run_agent(self, messages: list, client, source="candidate") -> tuple[str, list]:
        """One user turn through the trusted original agent/loop.py with the trusted
        `client`, the candidate prompt literal and candidate tools via `run_tool` only."""
        import agent.loop as loop

        tools, prompt = self.tool_schemas(source), self.prompt(source)
        # ponytail: module-global swap under one lock serialises turns, fine for v1 volumes
        with _LOOP_LOCK, contextlib.ExitStack() as stack:
            saved = loop.execute_tool, loop.TOOLS, loop.SYSTEM_PROMPT, loop.client
            stack.callback(_swap, loop, saved)
            _swap(loop, (lambda n, i: self.run_tool(n, i, source), tools, prompt, client))
            return loop.run_agent(messages)

    def close(self) -> None:
        """Remove only containers this instance started. `--rm` normally did it already."""
        for name in self.containers:
            self._remove(name)
        self.containers.clear()


def _swap(loop, values) -> None:
    loop.execute_tool, loop.TOOLS, loop.SYSTEM_PROMPT, loop.client = values
