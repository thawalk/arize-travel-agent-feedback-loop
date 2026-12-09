"""AX monitor bridge against the real store tables and the real outbox delivery lane.

Until A's store.monitor_alert/monitor_recovered land, a stub with the contract's signature
is installed, and only when store lacks them, so after integration these tests run A's code.
"""

import datetime as dt
import hashlib

import pytest

from feedback_loop import ax_monitor_bridge as bridge
from feedback_loop import native_quality, notify, store, workbench, worker

MID = "TW9uaXRvcjo3MDQxMzk6Q3BsbA=="  # DEMO clarification monitor ID, used offline only
FACT = native_quality.active_spec("clarification")["eval_name"]
COMBINED = "clarification_fact_0123456789ab"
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
    if control:
        source = bridge.CONTROL_EVAL
    filters = [("parent_id", ["NULL"]), ("attributes.feedback_loop.traffic_class",
               ["capability_probe" if control else "live"])]  # fmt: skip
    if not control:
        labels = (
            ["correct", "incorrect"]
            if source == native_quality.active_spec("tool_correctness")["eval_name"]
            else ["pass", "fail"]
        )
        filters.append((f"eval.{source}.label", labels))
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
    watches=(WATCH,),
    control=False,
):
    conn, db, status, *_ = env

    def fetch(mid):
        if isinstance(monitor, Exception):
            raise monitor
        return monitor

    now = T0 + dt.timedelta(minutes=minutes)
    return bridge.tick(conn, list(watches), fetch=fetch, control=control,
                       db_path=db, status_path=status, now=now)  # fmt: skip


def test_one_email_per_trigger_episode_and_rebreach_opens_a_new_one(env):
    conn, _, status_path, sent, deliver = env
    assert bridge.status(status_path)["state"] == "not_started"

    first = _tick(env, _monitor(), 0)
    assert first["monitors"][0]["action"] == "opened" and first["state"] == "connected"
    for minute in (1, 2):  # repeated polls of the same episode
        assert _tick(env, _monitor(), minute)["monitors"][0]["action"] == "open_unchanged"
    deliver()
    assert len(sent) == 1 and sent[0][2].endswith(".r1@feedback-loop.example.test>")
    assert "[QUALITY]" in sent[0][0] and "native AX judge: clarification_ctx_v2_dev" in sent[0][1]
    assert "Local checks are not included" in sent[0][1] and TURN["turn_id"] not in sent[0][1]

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


def test_mute_failures_and_wrong_eval_sources_never_notify(env):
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
    # Combined upload labels are no longer the monitored source.
    raw = _tick(env, _monitor(source=COMBINED), 4)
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
    control = bridge.Watch(
        "clarification", next(iter(bridge.CONTROL_MONITORS)), bridge.CONTROL_EVAL
    )
    assert _tick(env, _monitor(), 7, watches=(control,))["last_error_class"] == (
        "production_watches_control_monitor")  # fmt: skip
    conn.execute("INSERT INTO turns (turn_id, traffic_class, record, created_at)"
                 " VALUES ('t', 'live', '{}', 'x')")  # fmt: skip
    assert _tick(env, _monitor(), 8, watches=(control,), control=True)["last_error_class"] == (
        "control_db_has_live_turns")  # fmt: skip


def test_native_trigger_needs_no_fact_resolver_and_never_queues_repair(env):
    out = _tick(env, _monitor(), 0)["monitors"][0]
    assert out["action"] == "opened" and out["handoff"] == "human_only"
    assert env[0].execute("SELECT count(*) FROM jobs").fetchone()[0] == 0


def test_workbench_is_ready_to_alert_only_when_every_rate_monitor_has_a_known_unmuted_status(env):
    conn, db, status_path, *_ = env
    ids = {f: f"TW9uaXRvcjo{i}OkFsZXJ0" for i, f in enumerate(bridge.FAMILIES)}
    rate = [
        bridge.Watch(f, ids[f], native_quality.active_spec(f)["eval_name"]) for f in bridge.FAMILIES
    ]
    extra = bridge.Watch("clarification", "TW9uaXRvcjo5OkR1cGU=", FACT)

    def view(watches, status="cleared", muted=()):
        def fetch(mid):
            watch = next(w for w in watches if w.monitor_id == mid)
            return {**_monitor(status, muted=mid in muted, source=watch.fact_eval), "id": mid}

        bridge.tick(conn, watches, fetch=fetch, control=False,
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
    good = bridge.Watch(
        "helpfulness",
        "TW9uaXRvcjo4Okdvb2Q=",
        native_quality.active_spec("helpfulness")["eval_name"],
    )
    for bad in ("2026-12-08T10:00:00", "not-a-time"):  # naive, never machine local time
        out = bridge.tick(conn, [WATCH, good], fetch=lambda mid, bad=bad: {
            **_monitor(evaluated=bad if mid == MID else "2026-12-08T10:00:00Z",
                       source=FACT if mid == MID else good.fact_eval), "id": mid},
            control=False, db_path=db, status_path=status_path,
            now=T0)  # fmt: skip
        first, second = out["monitors"]
        assert (first["read"], first["reason"], first["evaluated_at"]) == (
            "error", "ax_evaluated_at_invalid", None)  # fmt: skip
        assert second["action"] in ("opened", "open_unchanged") and out["state"] == "error"
    assert [r[0] for r in conn.execute("SELECT rule FROM incidents")] == ["ax_rate_helpfulness"]


def test_native_only_source_contract_rejects_combined_upload_dependency():
    from feedback_loop import native_quality

    name = native_quality.active_spec("clarification")["eval_name"]
    native = bridge.Watch("clarification", MID, name)
    assert bridge.check_source(_monitor(source=name), native, control=False) is None
    combined = bridge.Watch("clarification", MID, COMBINED)
    assert (
        bridge.check_source(_monitor(source=COMBINED), combined, control=False)
        == "source_mismatch_policy"
    )


def test_tool_monitor_excludes_unknown_and_requires_its_decisive_labels(env):
    name = native_quality.active_spec("tool_correctness")["eval_name"]
    watch = bridge.Watch("tool_correctness", MID, name)
    monitor = _monitor(source=name)
    assert bridge.check_source(monitor, watch, control=False) is None
    monitor["primaryMetricWindow"]["filters"][-1]["dimensionValues"].append({"value": "unknown"})
    out = _tick(env, monitor, 0, watches=(watch,))
    assert out["state"] == "config_error"
    assert env[0].execute("SELECT count(*) FROM outbox").fetchone()[0] == 0


def test_poll_cli_runs_without_custom_fact_uploads_or_ledger(env, monkeypatch):
    import ax_monitor_bridge as cli

    conn, db, status_path, *_ = env
    monkeypatch.setattr(cli, "_key", lambda: "test-only-key")
    monkeypatch.setattr(cli, "_fetcher", lambda key: lambda mid: _monitor())
    assert (
        cli.main(
            [
                "--once",
                "--watch",
                "clarification=" + MID,
                "--db",
                str(db),
                "--status",
                str(status_path),
            ]
        )
        == 0
    )
    assert conn.execute("SELECT count(*) FROM outbox").fetchone()[0] == 1
    with pytest.raises(SystemExit):
        cli.main(["--once", "--repair-handoff"])


def test_preview_reads_the_selected_monitor_status_file(env):
    import workbench_preview
    from fastapi.testclient import TestClient

    _tick(env, _monitor(), 0)
    app = workbench_preview.build_app(env[1], "development", False, bridge_status=env[2])
    view = TestClient(app).get("/ops/state").json()["ax_bridge"]
    assert view["last_success_at"] == "2026-12-08T10:05:00+00:00"
    assert view["poll_interval_s"] == 30
    assert view["monitors"][0]["family"] == "clarification"
