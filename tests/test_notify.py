import email
import os
import smtplib
import socket

import pytest

from feedback_loop import notify


class FakeSMTP:
    """Records one SMTP conversation. `data_code` or `connect_error` simulate failures."""

    sent = []
    data_code = 250
    connect_error = None

    def __init__(self, host, port, timeout):
        if self.connect_error:
            raise self.connect_error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def ehlo(self):
        return 250, b"ok"

    def mail(self, sender):
        return 250, b"ok"

    def rcpt(self, recipient):
        return 250, b"ok"

    def data(self, raw):
        FakeSMTP.sent.append(raw)
        return self.data_code, b"queued"


@pytest.fixture
def fake_smtp():
    FakeSMTP.sent = []
    yield FakeSMTP


def test_smoke_is_accepted_and_sanitised_at_the_boundary(fake_smtp):
    result = notify.send(
        "[SMOKE][feedback-loop] test",
        notify.SMOKE_BODY + "Reply to ana.ruiz@example.test or 917-555-0136.\n",
        message_id="<smoke-0123456789ab@feedback-loop.example.test>",
        smtp=fake_smtp,
    )
    assert result == notify.SendResult(
        "accepted", 250, "<smoke-0123456789ab@feedback-loop.example.test>"
    )
    msg = email.message_from_bytes(fake_smtp.sent[0])
    assert msg["To"] == "engineering-product@example.test"
    assert msg["From"] == "feedback-loop@example.test"
    body = msg.get_payload(decode=True).decode()
    assert "not an agent-detected failure, no repair job started" in body
    assert "<EMAIL_ADDRESS>" in body and "<PHONE_NUMBER>" in body
    if notify.privacy.count_hits(body, ["ana.ruiz@example.test", "917-555-0136"]):
        pytest.fail("synthetic PII reached the SMTP payload", pytrace=False)


@pytest.mark.parametrize(
    "failure",
    [("connect_error", ConnectionRefusedError()), ("data_code", 554)],
    ids=["connection-refused", "data-554"],
)
def test_smtp_failure_is_never_reported_accepted(fake_smtp, monkeypatch, failure):
    monkeypatch.setattr(fake_smtp, *failure)
    with pytest.raises(notify.TransportError) as err:
        notify.send_smoke(smtp=fake_smtp)
    assert err.value.error_class in {"ConnectionRefusedError", "smtp_554"}


def test_non_loopback_host_is_refused(fake_smtp):
    with pytest.raises(ValueError):
        notify.send_smoke(host="smtp.example.com", smtp=fake_smtp)
    assert fake_smtp.sent == []


def _no_smtp(*args, **kwargs):
    pytest.fail("SMTP was called", pytrace=False)


@pytest.mark.parametrize(
    "message_id",
    [
        "<smoke-0123456789ab@feedback-loop.example.test>",
        "<I-0001.r1@feedback-loop.example.test>",
        "<M-0123456789abcdef0123456789abcdef.r12@feedback-loop.example.test>",
    ],
    ids=["smoke", "incident-r1", "monitor-r12"],
)
def test_canonical_message_ids_are_accepted(fake_smtp, message_id):
    result = notify.send(
        "[SMOKE][feedback-loop] t", "transport test", message_id=message_id, smtp=fake_smtp
    )
    assert result.status == "accepted"
    assert email.message_from_bytes(fake_smtp.sent[0])["Message-ID"] == message_id


# Synthetic only: fake email, fake key shapes, header injection, near-miss formats.
BAD_IDS = [
    "<sk-ant-FAKEFAKEFAKEFAKEFAKEFAKE00@feedback-loop.example.test>",
    "<sk-ant-FAKEFAKEFAKEFAKEFAKEFAKE00.ana.ruiz@example.test>",
    "<ak-00000000-fake-fake-fake-000000000000@feedback-loop.example.test>",
    "<smoke-0123456789ab@feedback-loop.example.test>\r\nBcc: ana.ruiz@example.test",
    "<I-0001.r0@feedback-loop.example.test>",
]


@pytest.mark.parametrize(
    "message_id", BAD_IDS, ids=["sk-ant-local", "pii-domain", "ak-local", "header-injection", "r0"]
)
def test_non_canonical_message_id_is_refused_before_smtp(message_id):
    with pytest.raises((notify.TransportError, ValueError)) as err:
        notify.send(
            "[SMOKE][feedback-loop] t", "transport test", message_id=message_id, smtp=_no_smtp
        )
    if any(s in str(err.value) for s in ("sk-ant-", "ak-0", "ana.ruiz", "example.test")):
        pytest.fail("refusal echoed the supplied Message-ID", pytrace=False)


def test_over_budget_sanitiser_never_reaches_smtp(fake_smtp):
    with pytest.raises(notify.TransportError) as err:
        notify.send_smoke(smtp=fake_smtp, budget_s=0)
    assert err.value.stage == "sanitise" and fake_smtp.sent == []


def test_default_suite_blocks_network():
    with pytest.raises(OSError, match="network blocked"):
        socket.create_connection(("192.0.2.1", 80), timeout=1)
    with pytest.raises(OSError, match="network blocked"):
        smtplib.SMTP("127.0.0.1", 1025, timeout=1)


@pytest.mark.mailpit
@pytest.mark.skipif(
    os.environ.get("FEEDBACK_LOOP_MAILPIT") != "1",
    reason="opt-in: set FEEDBACK_LOOP_MAILPIT=1 with feedback-loop-mailpit on 127.0.0.1:1025",
)
def test_live_mailpit_accepts_smoke():
    token, result = notify.send_smoke(smtp=smtplib.SMTP)
    assert result.status == "accepted" and result.smtp_code == 250
    assert token in result.message_id
