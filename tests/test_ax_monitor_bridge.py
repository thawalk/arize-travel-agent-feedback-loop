"""AX monitor bridge against the real store tables and the real outbox delivery lane.

Until A's store.monitor_alert/monitor_recovered land, a stub with the contract's signature
is installed, and only when store lacks them, so after integration these tests run A's code.
"""

import datetime as dt
import hashlib

import pytest

from feedback_loop import ax_monitor_bridge as bridge
from feedback_loop import notify, store, workbench, worker

MID = "TW9uaXRvcjo3MDQxMzk6Q3BsbA=="  # DEMO clarification monitor ID, used offline only
FACT = "clarification_fact_0123456789ab"
WATCH = bridge.Watch("clarification", MID, FACT)
TURN = {"turn_id": "6f1c2d3e-4a5b-4c6d-8e9f-0a1b2c3d4e5f", "trace_id": "a" * 32,
        "root_span_id": "b" * 16, "turn_at": "2026-12-08T09:00:00+00:00"}  # fmt: skip
T0 = dt.datetime(2026, 12, 8, 10, 5, tzinfo=dt.UTC)


def _stub_monitor_alert(conn, *, key, rule, rule_version, severity, subject, body):
    fp = hashlib.sha256(key.encode()).hexdigest()
    with store.tx(conn):
        if conn.execute(
            "SELECT 1 FROM incidents WHERE fingerprint=? AND status='open'", (fp,)
        ).fetchone():
            return None
        iid = f"I-{conn.execute('INSERT INTO incident_seq DEFAULT VALUES').lastrowid:04d}"
        conn.execute(
            "INSERT INTO incidents VALUES (?,?,?,?,?,'open',1,1,'needs_human','pending',NULL,?,?)",
            (iid, fp, rule, rule_version, severity, store.now(), store.now()),
        )
        conn.execute(
            "INSERT INTO outbox (dedupe_key, incident_id, revision, message_id, subject, body,"
            " status, next_at, created_at) VALUES (?,?,1,?,?,?,'pending',?,?)",
            (f"{iid}:r1", iid, f"<{iid}.r1@feedback-loop.example.test>", subject, body,
             store.now(), store.now()),
        )  # fmt: skip
    return iid, 1


def _stub_monitor_recovered(conn, key):
    fp = hashlib.sha256(key.encode()).hexdigest()
    with store.tx(conn):
        return (
            conn.execute(
                "UPDATE incidents SET status='recovered' WHERE fingerprint=? AND status='open'",
                (fp,),
            ).rowcount
            == 1
        )


@pytest.fixture
def env(tmp_path, monkeypatch):
    if not hasattr(store, "monitor_alert"):
        monkeypatch.setattr(store, "monitor_alert", _stub_monitor_alert, raising=False)
        monkeypatch.setattr(store, "monitor_recovered", _stub_monitor_recovered, raising=False)
    db = tmp_path / "feedback_loop.sqlite3"
    conn = store.connect(db)
    sent = []

    def send(subject, body, *, message_id):
        sent.append((subject, body, message_id))
        return notify.SendResult("accepted", 250, message_id)

    def deliver():
        while worker.deliver_step(conn, send):
            pass

    yield conn, db, tmp_path / "status.json", sent, deliver
    conn.close()


def _monitor(
    status="triggered", *, muted=False, source=FACT, evaluated="2026-12-08T10:00:00Z", mid=MID
):
    control = mid in bridge.CONTROL_MONITORS
    filters = [("parent_id", ["NULL"]), ("attributes.feedback_loop.traffic_class",
               ["capability_probe" if control else "live"])]  # fmt: skip
    if not control:
        filters.append((f"eval.{source}.label", ["pass", "fail"]))
    return {
        "id": mid, "status": status, "isTriggered": status == "triggered",
        "notificationsEnabled": not muted, "evaluatedAt": evaluated, "latestComputedValue": 0.9,
        "threshold": 0.95, "operator": "lessThan", "dataQualityMetric": "avg",
        "primaryMetricWindow": {"type": "moving", "windowLengthMs": 86_400_000,
                                "dimension": {"name": f"eval.{source}.score"},
                                "filters": [{"operator": "equals", "dimension": {"name": n},
                                             "dimensionValues": [{"value": v} for v in vs]}
                                            for n, vs in filters]},
    }  # fmt: skip


def _tick(
    env,
    monitor,
    minutes,
    *,
    resolve=lambda *a: [TURN],
    watches=(WATCH,),
    control=False,
    handoff=None,
):
    conn, db, status, *_ = env

    def fetch(mid):
        if isinstance(monitor, Exception):
            raise monitor
        return monitor

    now = T0 + dt.timedelta(minutes=minutes)
    return bridge.tick(conn, list(watches), fetch=fetch, resolve=resolve, control=control,
                       db_path=db, status_path=status, now=now, handoff=handoff)  # fmt: skip


def test_one_email_per_trigger_episode_and_rebreach_opens_a_new_one(env):
    conn, _, status_path, sent, deliver = env
    assert bridge.status(status_path)["state"] == "not_started"

    first = _tick(env, _monitor(), 0)
    assert first["monitors"][0]["action"] == "opened" and first["state"] == "connected"
    for minute in (1, 2):  # repeated polls of the same episode
        assert _tick(env, _monitor(), minute)["monitors"][0]["action"] == "open_unchanged"
    deliver()
    assert len(sent) == 1 and sent[0][2].endswith(".r1@feedback-loop.example.test>")
    assert "[QUALITY]" in sent[0][0] and TURN["turn_id"] in sent[0][1]

    assert _tick(env, _monitor("cleared"), 3)["monitors"][0]["action"] == "recovered"
    assert (
        _tick(env, _monitor(evaluated="2026-12-08T12:00:00Z"), 4)["monitors"][0]["action"]
        == "opened"
    )
    deliver()
    assert len({m for *_, m in sent}) == 2  # a re-breach is a new incident and Message-ID
    # rate families never queue a repair job, and the read model shows the last good poll
    assert conn.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0
    s = bridge.status(status_path)
    assert s["state"] == "connected" and s["poll_interval_s"] == bridge.POLL_S
    assert s["last_success_at"] == "2026-12-08T10:09:00+00:00"


def test_mute_failures_and_raw_native_sources_never_notify(env):
    conn, db, status_path, sent, deliver = env
    # Muted from the start: no incident at all.
    assert _tick(env, _monitor(muted=True), 0)["monitors"][0]["action"] == "muted_no_incident"
    # Unmuted, opened, then muted again before delivery: the retry is held, not sent.
    assert _tick(env, _monitor(), 1)["monitors"][0]["action"] == "opened"
    assert _tick(env, _monitor(muted=True), 2)["monitors"][0]["action"] == "muted_held"
    deliver()
    assert sent == []
    ok_at = bridge.status(status_path)["last_success_at"]

    # AX unreachable: error state, last success not advanced, no raw error text kept.
    out = _tick(env, RuntimeError("secret-bearing transport detail"), 3)
    assert out["state"] == "error" and out["last_success_at"] == ok_at
    assert "secret" not in status_path.read_text()
    # Still on the raw native judge label: config_error, never trusted, even when unmuted.
    raw = _tick(env, _monitor(source="clarification_ctx_v2_dev"), 4)
    assert raw["state"] == "config_error" and raw["degraded"] == [
        "clarification:source_mismatch_source_eval"]  # fmt: skip
    # noData is not healthy and not an alert: connected read, degraded monitor, no change.
    nodata = _tick(env, {**_monitor(), "status": "noData", "isTriggered": False}, 5)
    assert nodata["state"] == "connected" and nodata["degraded"] == [
        "clarification:ax_status_unknown"]  # fmt: skip
    deliver()
    assert sent == []

    # Unmuted while the same episode is open: the held email goes out once.
    assert _tick(env, _monitor(), 6)["monitors"][0]["action"] == "released"
    deliver()
    assert len(sent) == 1

    # CONTROL never shares production state or monitors.
    control = bridge.Watch("clarification", next(iter(bridge.CONTROL_MONITORS)), FACT)
    assert _tick(env, _monitor(), 7, watches=(control,))["last_error_class"] == (
        "production_watches_control_monitor")  # fmt: skip
    conn.execute("INSERT INTO turns (turn_id, traffic_class, record, created_at)"
                 " VALUES ('t', 'live', '{}', 'x')")  # fmt: skip
    assert _tick(env, _monitor(), 8, watches=(control,), control=True)["last_error_class"] == (
        "control_db_has_live_turns")  # fmt: skip


def test_repair_handoff_runs_once_per_new_incident_and_only_on_a_trusted_mapping(env):
    calls = []

    def handoff(conn, incident_id, family, turns):
        calls.append((incident_id, family, turns))
        return "queued"

    # Muted: no incident, so no handoff. Repeated polls of one episode: one call.
    _tick(env, _monitor(muted=True), 0, handoff=handoff)
    first = _tick(env, _monitor(), 1, handoff=handoff)["monitors"][0]
    _tick(env, _monitor(), 2, handoff=handoff)
    assert first["handoff"] == "queued" and len(calls) == 1
    assert calls[0][1:] == ("clarification", [{k: TURN[k] for k in
                            ("turn_id", "trace_id", "root_span_id", "turn_at")}])  # fmt: skip

    # A turn outside AX's window (an old turn whose fact was written late) is untrusted:
    # the alert still opens for a human, the handoff is skipped.
    old = {**TURN, "turn_at": "2026-12-07T09:00:00+00:00"}
    _tick(env, _monitor("cleared"), 3, handoff=handoff)
    second = _tick(env, _monitor(evaluated="2026-12-08T12:00:00Z"), 4, handoff=handoff,
                   resolve=lambda *a: [old])["monitors"][0]  # fmt: skip
    assert (second["action"], second["resolution"], second["handoff"]) == (
        "opened", "resolver_invalid", "skipped_untrusted_mapping")  # fmt: skip
    assert len(calls) == 1

    # A failing adapter is degraded for a human, and the email is still queued.
    def broken(*_):
        raise RuntimeError("adapter detail")

    _tick(env, _monitor("cleared"), 5)
    third = _tick(env, _monitor(evaluated="2026-12-08T14:00:00Z"), 6, handoff=broken)
    assert third["degraded"] == ["clarification:handoff_error"]
    conn = env[0]
    assert conn.execute("SELECT count(*) FROM outbox").fetchone()[0] == 3

    # CONTROL is never handed to repair, even when a handoff is passed in.
    control_db = env[1].parent / "control.sqlite3"
    control_env = (store.connect(control_db), control_db, env[1].parent / "c.json", [], None)
    control = bridge.Watch("clarification", next(iter(bridge.CONTROL_MONITORS)), FACT)
    out = _tick(control_env, _monitor(mid=control.monitor_id), 7, watches=(control,),
                control=True, handoff=handoff)["monitors"][0]  # fmt: skip
    control_env[0].close()
    assert (out["action"], out["handoff"], len(calls)) == ("opened", "skipped_control", 1)


def test_workbench_is_ready_to_alert_only_when_every_rate_monitor_has_a_known_unmuted_status(env):
    conn, db, status_path, *_ = env
    ids = {f: f"TW9uaXRvcjo{i}OkFsZXJ0" for i, f in enumerate(bridge.FAMILIES)}
    rate = [bridge.Watch(f, ids[f], FACT) for f in bridge.FAMILIES]
    extra = bridge.Watch("clarification", "TW9uaXRvcjo5OkR1cGU=", FACT)

    def view(watches, status="cleared", muted=()):
        def fetch(mid):
            return {**_monitor(status, muted=mid in muted), "id": mid}

        bridge.tick(conn, watches, fetch=fetch, resolve=lambda *a: [], control=False,
                    db_path=db, status_path=status_path, now=T0)  # fmt: skip
        return workbench.bridge_view(lambda: bridge.status(status_path), T0)

    # Every native monitor has no data: the bridge reads fine but none of them can fire.
    nodata = view(rate, "noData")
    assert (nodata["state"], nodata["alerting"]) == ("connected", "not_alerting")
    # A second monitor of one family is muted: that family is not ready either.
    mixed = view([*rate, extra], muted={extra.monitor_id})
    assert mixed["alerting"] == "not_alerting"
    ready = view(rate)
    assert ready["alerting"] == "healthy" and ready["reasons"] == []
    # AX's own evaluation time is shown as reported, separate from the bridge's last poll.
    assert {m["evaluated_at"] for m in ready["monitors"]} == {"2026-12-08T10:00:00+00:00"}


def test_a_bad_evaluated_at_is_one_monitor_error_and_the_poll_goes_on(env):
    conn, db, status_path, *_ = env
    good = bridge.Watch("helpfulness", "TW9uaXRvcjo4Okdvb2Q=", FACT)
    for bad in ("2026-12-08T10:00:00", "not-a-time"):  # naive, never machine local time
        out = bridge.tick(conn, [WATCH, good], fetch=lambda mid, bad=bad: {
            **_monitor(evaluated=bad if mid == MID else "2026-12-08T10:00:00Z"), "id": mid},
            resolve=lambda *a: [], control=False, db_path=db, status_path=status_path,
            now=T0)  # fmt: skip
        first, second = out["monitors"]
        assert (first["read"], first["reason"], first["evaluated_at"]) == (
            "error", "ax_evaluated_at_invalid", None)  # fmt: skip
        assert second["action"] in ("opened", "open_unchanged") and out["state"] == "error"
    assert [r[0] for r in conn.execute("SELECT rule FROM incidents")] == ["ax_rate_helpfulness"]
