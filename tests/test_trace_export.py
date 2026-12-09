"""Trace-only export cursor, using controlled local rows and no network or model calls."""

import json

import pytest

import v1_baseline as base
from feedback_loop import store, trace_export


def export_tick(*args, **kwargs):
    return trace_export.tick(
        *args, valid=lambda r: trace_export.eligible(r, base.replay_spans), **kwargs
    )


def add(conn, n, *, privacy="ok", source="local-capture"):
    tid = str(n)
    trace = f"{n:032x}"
    record = {
        "schema": "spans.v1",
        "trace_id": trace,
        "resource": {"attributes": {"openinference.project.name": "test"}, "schema_url": ""},
        "spans": [
            {
                "name": "agent.turn",
                "span_id": f"{n:016x}",
                "parent_span_id": None,
                "parent_is_remote": False,
                "trace_flags": 1,
                "kind": "INTERNAL",
                "start_time_ns": 100,
                "end_time_ns": 200,
                "status": {"code": "OK", "description": None},
                "scope": {"name": "test"},
                "attributes": {
                    "feedback_loop.privacy.status": "ok",
                    "input.value": "question",
                    "output.value": "reply",
                },
            }
        ],
    }
    conn.execute(
        "INSERT INTO turns(turn_id,trace_id,traffic_class,privacy_status,record,source_sha,"
        "spans,created_at)"
        " VALUES (?,?,'live',?,'{}',?,?,?)",
        (tid, trace, privacy, source, json.dumps(record), f"2026-12-09T00:00:{n:02d}Z"),
    )
    return record


def test_bootstrap_skips_history_and_exports_one_future_capture_once(tmp_path):
    db, cursor = tmp_path / "app.sqlite3", tmp_path / "trace.json"
    conn, sent = store.connect(db), []
    add(conn, 1)

    def send(record):
        return sent.append(record) or True

    assert export_tick(db, cursor, send=send, start_now=True)["status"] == "bootstrapped"
    assert sent == []
    expected = add(conn, 2)
    add(conn, 3, privacy="sanitiser_error")
    add(conn, 4, source=None)  # AX-imported rows must not feed themselves back into AX
    result = export_tick(db, cursor, send=send)
    assert (result["accepted"], result["skipped"]) == (1, 2)
    assert sent == [expected]
    assert export_tick(db, cursor, send=send)["accepted"] == 0
    assert sent == [expected]
    conn.close()


def test_failed_export_keeps_turn_pending_and_cursor_is_bound_to_source(tmp_path):
    db, cursor = tmp_path / "app.sqlite3", tmp_path / "trace.json"
    conn = store.connect(db)
    export_tick(db, cursor, send=lambda _: False, start_now=True)
    add(conn, 1)
    before = cursor.read_text()
    assert export_tick(db, cursor, send=lambda _: False)["status"] == "export_failed"
    assert cursor.read_text() == before
    assert export_tick(db, cursor, send=lambda _: True)["accepted"] == 1
    other = tmp_path / "other.sqlite3"
    store.connect(other).close()
    with pytest.raises(ValueError, match="identity"):
        export_tick(other, cursor, send=lambda _: True)
    conn.close()


@pytest.mark.parametrize("accepted", [True, False, SystemExit("missing_key")])
def test_native_quality_tick_exports_trace_before_reading_judgments(
    tmp_path, monkeypatch, accepted
):
    from types import SimpleNamespace

    import critical_loop as cl

    db, cursor = tmp_path / "app.sqlite3", tmp_path / "trace.json"
    conn = store.connect(db)
    export_tick(db, cursor, send=lambda _: False, start_now=True)
    add(conn, 1)
    order = []

    def send(record):
        order.append("export")
        if isinstance(accepted, SystemExit):
            raise accepted
        return accepted

    monkeypatch.setattr(cl, "send_trace", send)
    monkeypatch.setattr(cl.native_quality, "load_config", lambda _: {})
    monkeypatch.setattr(
        cl.native_quality, "tick", lambda *a, **kw: order.append("native read") or {"cursor": None}
    )
    monkeypatch.setattr(
        cl, "export_facts", lambda *a: pytest.fail("custom label upload"), raising=False
    )
    config = tmp_path / "native.json"
    config.write_text("{}")
    args = SimpleNamespace(
        alert_mode="ax",
        config=config,
        cursor=None,
        rate_state=None,
        db=db,
        control=False,
        trace_cursor=cursor,
        trace_from_now=True,
    )
    before = cursor.read_text()
    assert cl.quality_worker(args) == 0
    assert order == ["export", "native read"]
    if not accepted or isinstance(accepted, SystemExit):
        assert cursor.read_text() == before
    conn.close()


def test_malformed_record_does_not_block_a_valid_empty_output_error_trace(tmp_path):
    db, cursor = tmp_path / "app.sqlite3", tmp_path / "trace.json"
    conn, sent = store.connect(db), []
    export_tick(db, cursor, send=lambda _: False, start_now=True)
    add(conn, 1)
    conn.execute("UPDATE turns SET spans='not-json' WHERE turn_id='1'")
    error = add(conn, 2)
    root = error["spans"][0]
    root["attributes"]["output.value"] = ""
    root["status"] = {"code": "ERROR", "description": "HTTP 500"}
    conn.execute("UPDATE turns SET spans=? WHERE turn_id='2'", (json.dumps(error),))
    result = export_tick(db, cursor, send=lambda record: sent.append(record) or True)
    assert (result["accepted"], result["skipped"], result["invalid"]) == (1, 1, 1)
    assert sent == [error]
    assert export_tick(db, cursor, send=lambda _: pytest.fail("already accepted"))["accepted"] == 0
    conn.close()
