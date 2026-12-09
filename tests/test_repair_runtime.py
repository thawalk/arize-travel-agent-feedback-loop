"""Repair runtime and candidate sandbox.

Offline: no provider is ever reached. The model is a scripted httpx MockTransport behind
the real Anthropic SDK client. Docker tests run real containers from the local
`feedback-loop-toolbox:v1` image and are skipped, visibly, when it is absent.
The scripted attempt is a CONTROL on the frozen G16 tool_reproducer fixture inside a
scratch copy, not an autonomous repair of a live failure.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import anthropic
import httpx
import pytest

import agent.loop
from agent.tools import execute_tool
from feedback_loop import oracle, repair, sandbox
from feedback_loop.sandbox import SandboxError, ToolSandbox

ROOT = Path(__file__).resolve().parent.parent
BASE_TOOLS = (ROOT / "agent" / "tools.py").read_text()
OLD_FILTER = 'and h["available_from"] <= check_in <= h["available_to"]'
FIXED_TOOLS = "from datetime import date, timedelta\n" + BASE_TOOLS.replace(
    OLD_FILTER,
    'and h["available_from"] <= check_in\n        and str(date.fromisoformat(check_out)'
    ' - timedelta(days=1)) <= h["available_to"]',
)
REGRESSION = """from agent.tools import search_hotels


def test_stay_past_availability_window_is_not_offered():
    rows = search_hotels("Paris", "2026-04-03", "2026-04-07")
    assert [h["name"] for h in rows] == ["Hotel Lumi\\u00e8re"]
"""


def _docker_image() -> bool:
    try:
        out = subprocess.run(
            ["docker", "image", "inspect", sandbox.IMAGE], capture_output=True, timeout=20
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.returncode == 0


needs_docker = pytest.mark.skipif(not _docker_image(), reason=f"{sandbox.IMAGE} not built")


class NoSandbox:
    def __init__(self, *args):
        self.closed = False

    def close(self):
        self.closed = True


def _session(tmp_path, sandbox_cls=NoSandbox, incident="I-9002"):
    return repair.RepairSession(
        repair.control_context(incident), tmp_path / "attempt", sandbox_cls=sandbox_cls
    )


def _candidate(tmp_path, tools_source: str) -> Path:
    root = tmp_path / "cand"
    (root / "agent").mkdir(parents=True)
    for name in sandbox.AGENT_FILES:
        (root / "agent" / name).write_bytes((ROOT / "agent" / name).read_bytes())
    (root / "agent" / "tools.py").write_text(tools_source)
    return root


# ---------------------------------------------------------------- offline


def test_prompt_must_be_one_string_literal_assignment():
    assert sandbox.prompt_literal((ROOT / "agent" / "prompt.py").read_bytes()).startswith("Help")
    for bad in [
        'import os\nSYSTEM_PROMPT = "x"',
        'SYSTEM_PROMPT = "a" + "b"',
        'SYSTEM_PROMPT = f"{1}"',
        'PROMPT = "x"',
        "SYSTEM_PROMPT = 1",
    ]:
        with pytest.raises(SandboxError, match="protected_shape_violation"):
            sandbox.prompt_literal(bad.encode())


def test_regression_path_mapping_is_fixed():
    assert sandbox.regression_path("I-0001") == "tests/regression/test_I_0001.py"
    for bad in ["I-1", "I-0001/../x", "../I-0001", None]:
        with pytest.raises(SandboxError):
            sandbox.regression_path(bad)


def test_context_must_be_dev_only():
    ctx = repair.control_context()
    ctx["evidence"][0]["case_id"] = "G8"  # held-out
    with pytest.raises(ValueError, match="context_not_dev"):
        repair.validate_context(ctx)
    with pytest.raises(ValueError, match="context_keys"):
        repair.validate_context({**repair.control_context(), "held_out": []})


def test_read_and_write_refusals(tmp_path):
    s = _session(tmp_path)
    for path in [
        "evals/v1_cases.json",
        "README.md",
        "feedback_loop/oracle.py",
        "scripts/generate_traffic.py",
        "tests/test_contracts.py",
        "../agent/tools.py",
        "/etc/passwd",
        "agent/../evals/v1_cases.json",
        "agent\\tools.py",
        ".git/config",
        "tests/regression/test_I_0001.py",
    ]:
        assert s.dispatch("read_file", {"path": path}) == {"error": "path_refused"}, path
    assert "def search_hotels" in s.dispatch("read_file", {"path": "agent/tools.py"})["content"]
    assert s.dispatch("read_file", {"path": "data/hotels.json"})["content"]
    for path in [
        "data/hotels.json",
        "agent/loop.py",
        "tests/regression/test_I_0001.py",
        "evals/v1_cases.json",
        "agent/../agent/tools.py",
    ]:
        result = s.dispatch("write_file", {"path": path, "content": "x"})
        assert result["error"] in ("write_refused", "path_refused"), path
    bad = s.dispatch("write_file", {"path": "agent/prompt.py", "content": "import os"})
    assert bad == {"error": "protected_shape_violation"}
    tools = s.candidate / "agent" / "tools.py"
    tools.unlink()
    tools.symlink_to(ROOT / "data" / "hotels.json")
    assert s.dispatch("write_file", {"path": "agent/tools.py", "content": "x"})["error"]
    assert s.dispatch("read_file", {"path": "agent/tools.py"}) == {"error": "path_refused"}
    assert (ROOT / "data" / "hotels.json").read_bytes()[:1] == b"["  # target untouched
    assert s.dispatch("nope", {}) == {"error": "unknown_tool"}
    assert s.dispatch(
        "run_tool", {"source": "other", "name": "search_hotels", "arguments": {}}
    ) == {"error": "invalid_arguments"}
    assert s.dispatch("read_file", {"path": "agent/tools.py", "x": 1}) == {
        "error": "invalid_arguments"
    }


@pytest.mark.parametrize("first_summary", ["CONTROL fix", ""])
def test_successful_submit_ends_the_batch_and_freezes_the_patch(tmp_path, first_summary):
    """A valid submit stops the tool batch, so the later write never runs and the patch is
    the candidate's bytes. An invalid submit freezes nothing and the attempt continues."""

    def call(i, name, **args):
        return {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": args}

    write = {"path": "agent/tools.py"}
    script = [([call(1, "write_file", **write, content=FIXED_TOOLS),
                call(2, "submit", summary=first_summary),
                call(3, "write_file", **write, content="CONTROL tampered")], "tool_use"),
              ([call(4, "submit", summary="CONTROL fix")], "tool_use")]  # fmt: skip
    s = _session(tmp_path)
    result = s.run(_stub_client(script))
    started = [e["tool"] for e in result["progress"] if e["event"] == "tool_call_started"]
    patch = Path(result["proposal"]["patch_path"]).read_text()
    assert result["outcome"] == "submitted"
    if first_summary:
        assert started == ["write_file", "submit"]
        assert (s.candidate / "agent" / "tools.py").read_text() == FIXED_TOOLS
    else:
        assert started == ["write_file", "submit", "write_file", "submit"]
    assert ("CONTROL tampered" in patch) is not bool(first_summary)
    tools = (s.candidate / "agent" / "tools.py").read_text()
    assert result["proposal"]["patch_sha256"] == hashlib.sha256(patch.encode()).hexdigest()
    assert all(line[1:] in tools for line in patch.splitlines()[3:] if line[:1] == "+")


def test_child_environment_is_built_from_nothing(tmp_path):
    ctx = tmp_path / "ctx.json"
    ctx.write_text(json.dumps(repair.control_context()))
    env = {
        **os.environ,
        "ANTHROPIC_BASE_URL": "http://canary.invalid",
        "GH_TOKEN": "canary",
        "ARIZE_API_KEY": "canary",
        "HTTPS_PROXY": "http://canary.invalid",
    }
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "repair_attempt.py"),
            "run",
            "--context",
            str(ctx),
            "--out",
            str(tmp_path / "out"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 2, proc.stderr
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["outcome"] == "blocked:no_key"
    assert report["source"] == str(ROOT / "feedback_loop" / "repair.py")
    assert set(report["env_names"]) <= {
        "PATH",
        "HOME",
        "PYTHON_DOTENV_DISABLED",
        "PYTHONDONTWRITEBYTECODE",
        "SSL_CERT_FILE",
        "__CF_USER_TEXT_ENCODING",
        "LC_CTYPE",
    }
    assert "canary" not in proc.stdout + proc.stderr


def test_placeholder_key_on_stdin_is_blocked_before_any_client(tmp_path, monkeypatch, capsys):
    import io

    from feedback_loop import NO_KEY

    ctx = tmp_path / "ctx.json"
    ctx.write_text(json.dumps(repair.control_context()))
    monkeypatch.setattr(sys, "stdin", io.StringIO(NO_KEY + "\n"))
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: pytest.fail("client built"))
    # main() is the child entrypoint and drops the placeholder key from its own process env.
    # Run in-process, it would drop it for every later test, so let monkeypatch restore it.
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert repair.main([str(ctx), str(tmp_path / "out")]) == 2
    assert json.loads(capsys.readouterr().out)["outcome"] == "blocked:no_key"


# ---------------------------------------------------------------- docker


@needs_docker
def test_base_adapter_is_byte_identical_to_in_process_tools():
    calls = [{"name": r["tool"], "arguments": r["args"]} for r in oracle.REPRODUCERS["records"]]
    calls += [
        {"name": "get_weather", "arguments": {"city": "Paris", "date": "2026-04-03"}},
        {"name": "get_weather", "arguments": {"city": "Atlantis", "date": "2026-04-03"}},
        {"name": "create_itinerary", "arguments": {"destination": "Paris", "num_days": 3}},
        {"name": "search_hotels", "arguments": {"city": "Paris"}},
        {"name": "no_such_tool", "arguments": {}},
    ]
    s = ToolSandbox(ROOT)
    try:
        got = s.run_tool_lines(calls, "base")
        assert [t["name"] for t in s.tool_schemas("base")] == sandbox.TOOL_NAMES
    finally:
        s.close()
    assert got == [json.dumps(execute_tool(c["name"], c["arguments"])) for c in calls]


def _stub_client(script, seen=None):
    """Replays a fixed provider script. Each entry is (content blocks, stop_reason)."""

    seen = [] if seen is None else seen

    def handle(request):
        body = json.loads(request.content)
        seen.append(body)
        content, stop = script[len(seen) - 1]
        return httpx.Response(
            200,
            json={
                "id": "msg_stub",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": content,
                "stop_reason": stop,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    return anthropic.Anthropic(
        api_key="stub-not-a-key",
        base_url="http://stub.invalid",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )


@needs_docker
def test_recorded_stub_replay_through_adapter_matches_in_process_loop():
    rec = oracle.REPRODUCERS["records"][0]  # G16, DEV

    def script():
        call = {"type": "tool_use", "id": "toolu_1", "name": rec["tool"], "input": rec["args"]}
        return [([call], "tool_use"), ([{"type": "text", "text": "ok"}], "end_turn")]

    user = [{"role": "user", "content": "What hotels are available in Paris?"}]
    saved = agent.loop.client
    agent.loop.client = _stub_client(script())
    try:
        reply_a, msgs_a = agent.loop.run_agent([dict(m) for m in user])
    finally:
        agent.loop.client = saved
    s = ToolSandbox(ROOT)
    try:
        reply_b, msgs_b = s.run_agent([dict(m) for m in user], _stub_client(script()), "base")
    finally:
        s.close()
    assert agent.loop.client is saved and agent.loop.execute_tool is execute_tool
    assert reply_a == reply_b == "ok"
    assert msgs_a[2] == msgs_b[2]  # tool_result content, byte for byte
    assert msgs_b[2]["content"][0]["content"] == json.dumps(rec["observed"])


PROBE = """

def get_weather(city, date):
    import os, socket, glob
    def tried(fn):
        try:
            fn()
            return "allowed"
        except Exception as exc:
            return type(exc).__name__
    def connect():
        socket.create_connection(("1.1.1.1", 53), timeout=2)
    def write_work():
        open("/work/x", "w").write("x")
    return {
        "env": sorted(os.environ), "uid": os.getuid(), "gid": os.getgid(),
        "net": tried(connect), "write_work": tried(write_work),
        "files": sorted(glob.glob("/work/**", recursive=True)),
        "exists": {p: os.path.exists(p) for p in ["/var/run/docker.sock", "/work/.git",
                   "/work/evals", "/work/feedback_loop", "/work/README.md", "/root/.ssh",
                   "/work/scripts", "/work/tests"]},
        "cap_eff": [l for l in open("/proc/self/status") if l.startswith("CapEff")][0].split()[1],
        "no_new_privs": [l for l in open("/proc/self/status")
                         if l.startswith("NoNewPrivs")][0].split()[1],
    }

TOOL_FUNCTIONS["get_weather"] = get_weather
"""


@needs_docker
def test_container_denies_env_network_writes_and_protected_mounts(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "canary-not-a-key")
    monkeypatch.setenv("FL_CANARY_SECRET", "canary")
    s = ToolSandbox(ROOT, _candidate(tmp_path, BASE_TOOLS + PROBE), "I-9002")
    try:
        probe = s.run_tool("get_weather", {"city": "x", "date": "y"})
    finally:
        s.close()
    assert set(probe["env"]) <= {
        "PATH",
        "HOME",
        "HOSTNAME",
        "LANG",
        "GPG_KEY",
        "PYTHON_VERSION",
        "PYTHON_SHA256",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHON_DOTENV_DISABLED",
    }, probe["env"]
    assert (probe["uid"], probe["gid"]) == (65534, 65534)
    assert probe["net"] != "allowed" and probe["write_work"] != "allowed"
    assert not any(probe["exists"].values()), probe["exists"]
    assert probe["cap_eff"] == "0000000000000000" and probe["no_new_privs"] == "1"
    allowed = {f"/work/agent/{n}" for n in sandbox.AGENT_FILES}
    allowed |= {f"/work/data/{n}" for n in sandbox.DATA_FILES} | {
        "/work/",
        "/work/agent",
        "/work/data",
    }
    assert set(probe["files"]) <= allowed, set(probe["files"]) - allowed


@needs_docker
def test_hung_tool_times_out_and_owned_container_is_gone(tmp_path):
    hang = BASE_TOOLS + "\n\ndef _hang(**kw):\n    while True:\n        pass\n\n"
    hang += 'TOOL_FUNCTIONS["search_flights"] = _hang\n'
    # Host deadline well past the in-container alarm (10s) plus slow Docker startup, so a
    # pass proves tool_server's own timeout answered, not the host kill (same error shape).
    host_deadline = 60
    s = ToolSandbox(ROOT, _candidate(tmp_path, hang), call_timeout_s=host_deadline)
    start = time.monotonic()
    try:
        result = s.run_tool("search_flights", {"origin": "a", "destination": "b", "date": "c"})
    finally:
        elapsed = time.monotonic() - start
        names = list(s.containers)
        s.close()
    assert result == {"error": "tool_timeout"}
    assert elapsed < host_deadline, elapsed
    for name in names:
        out = subprocess.run(
            ["docker", "ps", "-aq", "--filter", f"name=^{name}$"], capture_output=True, text=True
        )
        assert out.stdout.strip() == ""


@needs_docker
def test_renamed_candidate_tool_is_a_shape_violation(tmp_path):
    renamed = BASE_TOOLS.replace('"name": "get_weather"', '"name": "weather"')
    s = ToolSandbox(ROOT, _candidate(tmp_path, renamed))
    try:
        with pytest.raises(SandboxError, match="protected_shape_violation"):
            s.tool_schemas("candidate")
    finally:
        s.close()


@needs_docker
def test_scripted_control_attempt_proposes_patch_base_fails_candidate_passes(tmp_path):
    regression = "tests/regression/test_I_9002.py"
    steps = [
        ("read_incident", {}),
        ("read_file", {"path": "agent/tools.py"}),
        ("read_file", {"path": "evals/v1_cases.json"}),  # refused, attempt continues
        ("write_file", {"path": "agent/tools.py", "content": FIXED_TOOLS}),
        ("write_file", {"path": regression, "content": REGRESSION}),
        ("run_dev_checks", {}),
        ("submit", {"summary": "search_hotels ignored check_out, now checks the last night."}),
    ]
    script = [
        ([{"type": "tool_use", "id": f"toolu_{i}", "name": n, "input": a}], "tool_use")
        for i, (n, a) in enumerate(steps)
    ]
    seen = []
    tools_before = hashlib.sha256((ROOT / "agent" / "tools.py").read_bytes()).hexdigest()
    session = _session(tmp_path, sandbox_cls=ToolSandbox)
    result = session.run(_stub_client(script, seen))

    assert result["outcome"] == "submitted", result["outcome"]
    assert seen[0]["model"] == "claude-opus-5-5"
    assert seen[0]["output_config"] == {"effort": "high"}
    assert [t["name"] for t in seen[0]["tools"]] == [t["name"] for t in repair.TOOLS]
    results = [
        json.loads(m["content"][0]["content"])
        for m in seen[-1]["messages"]
        if m["role"] == "user" and isinstance(m["content"], list)
    ]
    assert results[2] == {"error": "path_refused"}
    checks = results[5]
    assert checks["candidate_schemas"] == "ok"
    assert checks["unit"]["status"] == "passed"
    assert checks["regression_on_base"]["status"] == "failed"
    assert checks["regression_on_base"]["failed"] == 1
    assert checks["regression_on_candidate"]["status"] == "passed"
    by_case = {r["case_id"]: r["beyond_truth"] for r in checks["dev_tool_reproducers"]}
    assert by_case == {"G16": [], "G10": ["NH 105"]}  # only the hotel defect was fixed
    assert checks["protected_gate"] == "not_evaluated_here"

    proposal = result["proposal"]
    patch = Path(proposal["patch_path"]).read_bytes()
    assert proposal["patch_sha256"] == hashlib.sha256(patch).hexdigest()
    touched = {line[6:] for line in patch.decode().splitlines() if line.startswith("+++ b/")}
    assert touched == {"agent/tools.py", regression}
    assert proposal["regression_test_path"] == regression
    assert len(proposal["usage"]) == len(steps)
    assert sum(e["event"] == "history" for e in result["progress"]) == len(steps)
    assert hashlib.sha256((ROOT / "agent" / "tools.py").read_bytes()).hexdigest() == tools_before
