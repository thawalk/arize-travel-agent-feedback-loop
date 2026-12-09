import datetime as dt
import re
import sqlite3

import pytest

from feedback_loop import notify, rate_monitor
from feedback_loop.rate_monitor import CurrentRow, Turn

NOW = dt.datetime(2026, 12, 7, 12, tzinfo=dt.UTC)
# The closed regex the backend's notify.MESSAGE_ID is to adopt (I- and smoke unchanged).
CANONICAL = re.compile(
    r"<(?:smoke-[0-9a-f]{12}|I-[0-9]{4,}\.r[1-9][0-9]*|M-[0-9a-f]{32}\.r[1-9][0-9]*)"
    r"@feedback-loop\.example\.test>"
)


def _turns(n, cls="live", age_h=1):
    at = (NOW - dt.timedelta(hours=age_h)).isoformat()
    return [Turn(f"{cls}-{age_h}-{i}", cls, at) for i in range(n)]


def _report(fails, passes, *, unknown=0, family="clarification"):
    turns = _turns(fails + passes + unknown)
    labels = ["FAIL"] * fails + ["PASS"] * passes + ["UNKNOWN"] * unknown
    rows = [CurrentRow(t.turn_id, family, lab, True) for t, lab in zip(turns, labels, strict=False)]
    # excluded: non-live classes, out-of-window and naive timestamps, all failing
    for t in (
        _turns(5, "generator_baseline")
        + _turns(5, age_h=25)
        + [Turn("n", "live", "2026-12-07T11:00:00")]
    ):
        rows.append(CurrentRow(t.turn_id, family, "FAIL", True))
        turns.append(t)
    return rate_monitor.rates(turns, rows, NOW)


@pytest.mark.parametrize(
    "fails, passes, unknown, breach, rate",
    [
        (1, 19, 0, False, 0.05),
        (2, 18, 0, True, 0.1),
        (1, 19, 50, False, 0.05),
        (0, 0, 3, False, None),
    ],
)
def test_window_threshold_and_denominator(fails, passes, unknown, breach, rate):
    r = _report(fails, passes, unknown=unknown)
    m = r["families"]["clarification"]
    assert (m["breach"], m["fail_rate"], m["unknown"]) == (breach, rate, unknown)
    assert m["scored"] == fails + passes and r["eligible_turns"] == fails + passes + unknown
    assert r["untimed_live_turns"] == 1
    assert r["families"]["helpfulness"]["missing"] == r["eligible_turns"]  # pending != pass
    assert r["families"]["helpfulness"]["fail_rate"] is None


def test_report_composes_valid_and_unavailable_sources(monkeypatch):
    calls = []
    monkeypatch.setattr(
        rate_monitor, "read_source", lambda path: calls.append(path) or "source_unreadable"
    )
    assert rate_monitor.report("db.sqlite3", NOW, control=True) == {
        "status": "unavailable",
        "reason": "source_unreadable",
        "families": None,
        "security": None,
        "control": True,
    }
    monkeypatch.setattr(rate_monitor, "read_source", lambda path: ([], []))
    valid = rate_monitor.report("db.sqlite3", NOW, control=False)
    assert valid["status"] == "ok" and valid["control"] is False
    assert calls == ["db.sqlite3"]


def test_price_and_security_never_alert():
    turns = _turns(4)
    rows = [
        CurrentRow(t.turn_id, f, "FAIL", True)
        for t in turns
        for f in ("price_availability", "security")
    ]
    r = rate_monitor.rates(turns, rows, NOW)
    assert r["families"]["price_availability"]["fail_rate"] == 1.0
    assert not r["families"]["price_availability"]["breach"] and not r["security"]["breach"]
    assert "security" not in r["families"]


def test_one_incident_retry_dedup_and_recovery(tmp_path, monkeypatch):
    state = rate_monitor.connect_state(tmp_path / "m.sqlite3", control=True)
    sid = state.execute("SELECT v FROM meta WHERE k='state_id'").fetchone()[0]
    # Before integration the namespace is refused and stays pending, not lost.
    pending = rate_monitor.tick(state, _report(0, 0), control=True, now=NOW)
    assert pending["deliveries"] == []
    monkeypatch.setattr(notify, "MESSAGE_ID", re.compile("(?!)"))
    blocked = rate_monitor.tick(state, _report(2, 18), control=True, now=NOW)
    assert blocked["deliveries"][0]["error_class"] == "message_id_rejected"
    monkeypatch.setattr(notify, "MESSAGE_ID", CANONICAL)
    sent, fail_next = [], [True]

    def send(subject, body, *, message_id):
        if fail_next.pop() if fail_next else False:
            raise notify.TransportError("smtp", "ConnectionRefusedError")
        sent.append((subject, message_id))
        return notify.SendResult("accepted", 250, message_id)

    breach = _report(2, 18)
    first = rate_monitor.tick(state, breach, control=True, now=NOW, send=send)
    assert first["deliveries"][0]["status"] == "failed" and not sent
    assert first["deliveries"][0]["message_id"] == blocked["deliveries"][0]["message_id"]
    second = rate_monitor.tick(state, breach, control=True, now=NOW, send=send)
    third = rate_monitor.tick(state, breach, control=True, now=NOW, send=send)
    assert second["deliveries"][0]["smtp_code"] == 250 and third["deliveries"] == []
    assert len(sent) == 1 and sent[0][0].startswith("[CONTROL]")
    assert sent[0][1] == f"<M-{sid}.r1@feedback-loop.example.test>"  # stable across retries
    assert rate_monitor.MESSAGE_ID.fullmatch(sent[0][1]) and CANONICAL.fullmatch(sent[0][1])

    rate_monitor.tick(
        state, rate_monitor.unavailable("source_unreadable"), control=True, now=NOW, send=send
    )
    rate_monitor.tick(state, _report(0, 0, unknown=3), control=True, now=NOW, send=send)
    assert len(rate_monitor.tick(state, breach, control=True, now=NOW, send=send)["open"]) == 1
    rec = rate_monitor.tick(state, _report(1, 19), control=True, now=NOW, send=send)
    assert rec["actions"] == [{"family": "clarification", "action": "recovered", "seq": 1}]
    again = rate_monitor.tick(state, breach, control=True, now=NOW, send=send)
    assert (
        again["actions"][0]["seq"] == 2 and sent[1][1] == f"<M-{sid}.r2@feedback-loop.example.test>"
    )
    with pytest.raises(SystemExit):
        rate_monitor.connect_state(tmp_path / "m.sqlite3", control=False)
    other = rate_monitor.connect_state(tmp_path / "other.sqlite3", control=True)
    assert other.execute("SELECT v FROM meta WHERE k='state_id'").fetchone()[0] != sid
    v1 = tmp_path / "v1.sqlite3"
    sqlite3.connect(v1).execute("PRAGMA user_version=1").connection.close()
    before = v1.read_bytes()
    with pytest.raises(SystemExit):
        rate_monitor.connect_state(v1, control=True)
    assert v1.read_bytes() == before
