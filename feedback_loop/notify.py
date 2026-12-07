"""SMTP transport to the local Mailpit inbox (plan D3).

Subject and body are sanitised here, at the boundary, whatever the caller did.
The Message-ID must match one of our two canonical formats and is never caller text.
A send that the server accepts with SMTP 250 is reported as `accepted`, never
`delivered`: delivery is proven only by reading the message back in the inbox.
Sender and recipient are fixed .test addresses and the host must be loopback,
so nothing can reach a real person.

    uv run python -m feedback_loop.notify smoke   # one transport smoke message
"""

import argparse
import json
import re
import smtplib
import sys
import uuid
from dataclasses import asdict, dataclass
from email.message import EmailMessage
from email.utils import formatdate

from feedback_loop import privacy

SENDER = "feedback-loop@example.test"
RECIPIENT = "engineering-product@example.test"
MESSAGE_ID_DOMAIN = "feedback-loop.example.test"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
# Only our own deterministic IDs: a smoke token, incident + revision (I-0001.r1), or a rate
# monitor state UUID + incident sequence (M-<32 hex>.r1), so a retry of the same revision
# reuses its Message-ID. No caller text reaches the header.
MESSAGE_ID = re.compile(
    r"<(?:smoke-[0-9a-f]{12}|I-[0-9]{4,}\.r[1-9][0-9]*|M-[0-9a-f]{32}\.r[1-9][0-9]*)"
    r"@feedback-loop\.example\.test>"
)
SMOKE_BODY = (
    "This is a transport smoke, not an agent-detected failure, no repair job started.\n"
    "It checks only that the feedback loop can hand a sanitised message to the local inbox.\n"
)


class TransportError(Exception):
    """A send that did not reach SMTP 250. Carries no message content."""

    def __init__(self, stage: str, error_class: str):
        super().__init__(f"{stage} failed: {error_class}")
        self.stage = stage
        self.error_class = error_class


@dataclass(frozen=True)
class SendResult:
    status: str  # always "accepted": SMTP 250, delivery unverified until inbox readback
    smtp_code: int
    message_id: str


def send(
    subject: str,
    body: str,
    *,
    message_id: str,
    host: str = "127.0.0.1",
    port: int = 1025,
    smtp=smtplib.SMTP,
    budget_s: float = privacy.BUDGET_S,
) -> SendResult:
    if host not in LOOPBACK:
        raise ValueError("refusing non-loopback SMTP host; only local Mailpit is allowed")
    if not isinstance(message_id, str) or not MESSAGE_ID.fullmatch(message_id):
        raise ValueError("message_id is not a canonical feedback-loop Message-ID")
    try:  # fail closed: no SMTP connection unless sanitising finished within budget
        clean = privacy.sanitise_payload({"subject": subject, "body": body}, budget_s=budget_s)
    except privacy.PrivacyError as exc:
        raise TransportError("sanitise", exc.error_class) from None
    subject, body = clean["subject"], clean["body"]

    msg = EmailMessage()
    msg["From"] = SENDER
    msg["To"] = RECIPIENT
    msg["Subject"] = subject
    msg["Date"] = formatdate(localtime=False)
    msg["Message-ID"] = message_id
    msg.set_content(body)
    try:
        with smtp(host, port, timeout=10) as conn:
            conn.ehlo()
            code, _ = conn.mail(SENDER)
            if code != 250:
                raise TransportError("mail_from", f"smtp_{code}")
            code, _ = conn.rcpt(RECIPIENT)
            if code not in (250, 251):
                raise TransportError("rcpt_to", f"smtp_{code}")
            code, _ = conn.data(msg.as_bytes())
    except TransportError:
        raise
    except (OSError, smtplib.SMTPException) as exc:
        raise TransportError("smtp", type(exc).__name__) from None
    if code != 250:
        raise TransportError("data", f"smtp_{code}")
    return SendResult("accepted", code, message_id)


def send_smoke(**kwargs) -> tuple[str, SendResult]:
    """Send one clearly labelled transport smoke message with a unique Message-ID."""
    token = uuid.uuid4().hex[:12]
    message_id = f"<smoke-{token}@{MESSAGE_ID_DOMAIN}>"
    subject = f"[SMOKE][feedback-loop] transport smoke {token}"
    body = f"{SMOKE_BODY}Smoke token: {token}\n"
    return token, send(subject, body, message_id=message_id, **kwargs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["smoke"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=1025)
    args = parser.parse_args()
    try:
        token, result = send_smoke(host=args.host, port=args.port)
    except TransportError as exc:
        print(json.dumps({"status": "failed", "stage": exc.stage, "error_class": exc.error_class}))
        return 1
    out = {**asdict(result), "token": token, "delivery": "unverified until inbox readback"}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
