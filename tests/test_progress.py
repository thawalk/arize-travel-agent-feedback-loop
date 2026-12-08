"""`/chat/async` progress through the real serve app with a stub provider (CONTROL, offline)."""

import json
import sqlite3

import anthropic
import critical_loop as cl
import httpx
from starlette.testclient import TestClient
from test_critical_loop import G16, VALID, _transport

import agent.api
import agent.loop
from feedback_loop import store


def _app(tmp_path, transport):
    agent.api.CONVERSATIONS.clear()
    agent.loop.client = anthropic.Anthropic(
        api_key="stub-not-a-key", max_retries=0, http_client=httpx.Client(transport=transport)
    )
    db = tmp_path / "db.sqlite3"
    traced = cl.build_app(store.connect(db), provider_label="stub", source_sha="test-sha")
    return cl.with_progress(traced, db, "development"), db


def _events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        name, data = (line.split(": ", 1)[1] for line in block.splitlines())
        out.append((name, json.loads(data)))
    return out


def test_async_turn_streams_hook_events_and_reply_after_durable_turn(tmp_path):
    app, db = _app(tmp_path, _transport(VALID))
    with TestClient(app, client=("127.0.0.1", 50000)) as http:
        blocking = http.post("/chat", json={"message": G16})
        assert blocking.status_code == 200 and blocking.json()["reply"] == VALID
        started = http.post("/chat/async", json={"message": G16})
        assert started.status_code == 202
        turn_id = started.json()["turn_id"]
        for path in (f"/turns/{turn_id}/events", f"/ops/progress/{turn_id}"):
            events = _events(http.get(path).text)
            assert [n for n, _ in events] == ["source", "received", "llm_call_started",
                "tool_call_started", "tool_call_finished", "llm_call_started", "reply_ready",
                "end"]  # fmt: skip
            assert events[0][1] == {"label": "integrated"}
            assert {k for _, d in events[1:-1] for k in d} <= {"event", "at", "tool"}
            assert {d.get("tool") for n, d in events if n.startswith("tool")} == {"search_hotels"}
        assert http.get(f"/turns/{turn_id}").json()["reply"] == VALID
        state = http.get("/ops/state").json()
    assert state["progress"] == {"available": True, "label": "integrated"}
    # The async ID is the durable turn ID, stored before reply_ready.
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM turns WHERE turn_id=?", (turn_id,)).fetchone()[0]
    assert len(state["turns"]) == 2


def test_failed_capture_is_failed_not_reply_ready_and_unknown_turn_says_so(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, _transport(VALID))
    monkeypatch.setattr(store, "record_turn", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    with TestClient(app, client=("127.0.0.1", 50000)) as http:
        turn_id = http.post("/chat/async", json={"message": G16}).json()["turn_id"]
        names = [n for n, _ in _events(http.get(f"/turns/{turn_id}/events").text)]
        assert names[-2:] == ["failed", "end"] and "reply_ready" not in names
        assert http.get(f"/turns/{turn_id}").json() == {"status": "failed", "http_status": 503}
        other = "00000000-0000-4000-8000-000000000000"
        assert _events(http.get(f"/turns/{other}/events").text)[1] == (
            "unknown", {"event": "unknown", "reason": "not_in_memory"})  # fmt: skip
        assert http.get(f"/turns/{other}").status_code == 404


def test_failing_progress_hook_logs_a_constant_not_the_exception_class(caplog):
    from feedback_loop import tracing

    class FLCANARYHookError7F3A(Exception):
        pass

    def hook(event, tool=None):
        raise FLCANARYHookError7F3A("FLCANARY-message-7F3A")

    turn = tracing._Turn("live", 0, progress=hook)
    with caplog.at_level("DEBUG"):
        tracing._notify(turn, "received")
    assert [r.getMessage() for r in caplog.records] == ["progress hook failed"]
    assert "FLCANARY" not in caplog.text


def test_instrument_wrappers_do_not_outlive_the_test():
    """Runs after the _app tests above: tracing.instrument must not leak into later tests."""
    import agent.tools

    assert agent.loop.execute_tool is agent.tools.execute_tool
