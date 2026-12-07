"""Turn tracing around the unchanged starter `/chat` app (plan D1, D2, D7).

`instrument(tracer_provider)` changes no file under agent/. It wraps, in memory:
- `agent.api.app`, one AGENT root span per POST /chat (one user turn),
- `agent.loop.client.messages.create`, one LLM child per provider call,
- `agent.loop.execute_tool`, one TOOL child per tool call.

Privacy: no span exists while a turn runs. The wrappers only keep timings and a
reference to the original message list in RAM. When the turn ends, a plain copy goes
through `privacy.process_turn`, and only then are spans created, with the recorded
start/end times, from the sanitised payload. On a sanitiser error the spans carry
metadata only (kinds, fixed names, timings, token counts, model, status) and
`feedback_loop.privacy.status=sanitiser_error`. `record_exception` is never used,
because it formats raw messages and tracebacks; spans get the exception class and the
sanitised message. The unhandled-exception traceback uvicorn would log is swallowed
after the 500 is sent, replaced by one log line of IDs and counts.

Durable hand-off: with a `sink`, every response message is held in memory until the
sink has returned for this turn's sanitised record, then released unchanged. If the
sink raises, the client gets a plain 503 instead of the held reply, so no reply is
completed without its turn being stored (lost-before-ack, not lost-after-ack).

Span names are fixed: `agent.turn`, `llm.messages.create`, and a tool name only when it
is one of the starter's four tools, otherwise `tool.unknown`.
"""

import contextvars
import functools
import hmac
import json
import logging
import re
import secrets
import time
import uuid
from dataclasses import dataclass, field

from openinference.semconv.trace import OpenInferenceSpanKindValues as Kind
from openinference.semconv.trace import SpanAttributes as Attr
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from starlette.concurrency import run_in_threadpool

import agent.api
import agent.loop
from agent.prompt import SYSTEM_PROMPT
from agent.tools import TOOL_FUNCTIONS
from feedback_loop import privacy

log = logging.getLogger(__name__)

# Plan D2. The header is honoured only from loopback, absent means live, unknown is 400.
TRAFFIC_CLASSES = {
    "live",
    "generator_baseline",
    "challenge",
    "golden_replay",
    "experiment",
    "ci",
    "synthetic_privacy",
}
LOOPBACK = {"127.0.0.1", "::1"}
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# conversation_id is client-supplied free text: non-UUIDs become a keyed hash, linkable
# within this process only.
_SESSION_KEY = secrets.token_bytes(32)
_current = contextvars.ContextVar("feedback_loop_turn", default=None)
JSON = "application/json"


@dataclass
class _Turn:
    traffic_class: str
    start_ns: int
    end_ns: int = 0
    calls: list = field(default_factory=list)  # LLM and TOOL call records, in order
    messages: list | None = None  # the original list object, read once at the end


def _plain(value):
    """JSON-shaped copy of messages holding SDK blocks. Never mutates the original."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


def _session_id(conversation_id):
    if not isinstance(conversation_id, str) or not conversation_id:
        return None
    if _UUID.fullmatch(conversation_id):
        return conversation_id
    digest = hmac.new(_SESSION_KEY, conversation_id.encode(), "sha256").hexdigest()
    return "hmac-" + digest[:32]


def _wrap_create(create):
    @functools.wraps(create)
    def traced_create(*args, **kwargs):
        turn = _current.get()
        if turn is None:
            return create(*args, **kwargs)
        messages = kwargs.get("messages")
        call = {
            "kind": "LLM",
            "start_ns": time.time_ns(),
            "n_messages": len(messages) if isinstance(messages, list) else 0,
            "requested_model": str(kwargs.get("model")),
        }
        turn.messages = messages
        turn.calls.append(call)
        try:
            response = create(*args, **kwargs)
        except Exception as exc:
            call["error_class"] = type(exc).__name__
            raise
        finally:
            call["end_ns"] = time.time_ns()
        usage = response.usage
        call.update(
            model=response.model,
            stop_reason=response.stop_reason,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read=usage.cache_read_input_tokens or 0,
            cache_write=usage.cache_creation_input_tokens or 0,
        )
        return response

    traced_create._feedback_loop = True
    return traced_create


def _wrap_tool(execute_tool):
    @functools.wraps(execute_tool)
    def traced_execute_tool(name, tool_input):
        turn = _current.get()
        if turn is None:
            return execute_tool(name, tool_input)
        call = {"kind": "TOOL", "start_ns": time.time_ns(), "name": name}
        turn.calls.append(call)
        try:
            result = execute_tool(name, tool_input)
        except Exception as exc:
            call["error_class"] = type(exc).__name__
            raise
        finally:
            call["end_ns"] = time.time_ns()
        call["tool_error"] = isinstance(result, dict) and "error" in result
        return result

    traced_execute_tool._feedback_loop = True
    return traced_execute_tool


def _tool_blocks(messages: list, start: int):
    """This turn's (tool_use, tool_result) blocks in execution order. The loop executes
    tool_use blocks in order and appends their results in the same order."""
    uses, results = [], []
    for message in messages[start:]:
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            continue
        for block in message["content"]:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind == "tool_use" and message.get("role") == "assistant":
                uses.append(block)
            elif kind == "tool_result":
                results.append(block)
    return uses, results


def _json_body(raw: bytes) -> dict:
    try:
        body = json.loads(raw)
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


class TracedChat:
    """ASGI wrapper: one sanitised AGENT trace per POST /chat, everything else untouched."""

    def __init__(self, app, tracer, *, provider_label: str, artifact_path=None, sink=None):
        self.app = app
        self.tracer = tracer
        self.provider_label = provider_label
        self.artifact_path = artifact_path
        self.sink = sink  # sink(record, scope), called before the response is released

    async def __call__(self, scope, receive, send):
        if not (scope["type"] == "http" and scope["path"] == "/chat" and scope["method"] == "POST"):
            return await self.app(scope, receive, send)
        header = dict(scope.get("headers") or []).get(b"x-traffic-class")
        client = (scope.get("client") or ("",))[0]
        traffic_class = "live"
        if header is not None and client in LOOPBACK:
            traffic_class = header.decode("latin-1")
            if traffic_class not in TRAFFIC_CLASSES:
                await _send_plain(send, 400, b"unknown X-Traffic-Class")
                return

        request_body = bytearray()
        response = {"status": None, "body": bytearray()}
        held = []  # with a sink, response messages wait here until the sink has returned

        async def receive_copy():
            message = await receive()
            if message["type"] == "http.request":
                request_body.extend(message.get("body", b""))
            return message

        async def send_copy(message):
            if message["type"] == "http.response.start":
                response["status"] = message["status"]
            elif message["type"] == "http.response.body":
                response["body"].extend(message.get("body", b""))
            if self.sink is not None:
                held.append(message)
            else:
                await send(message)

        turn = _Turn(traffic_class, time.time_ns())
        token = _current.set(turn)
        error = None
        try:
            await self.app(scope, receive_copy, send_copy)
        except Exception as exc:  # Starlette has already sent the 500 and re-raised
            error = exc
            if response["status"] is None:
                response["status"] = 500
                await _send_plain(send_copy, 500, b"Internal Server Error")
        finally:
            _current.reset(token)
            turn.end_ns = time.time_ns()
        try:
            await run_in_threadpool(self._finish, turn, bytes(request_body), response, error, scope)
        except Exception as exc:  # telemetry never logs content
            log.error("trace capture failed error_class=%s", type(exc).__name__)
            if self.sink is not None:  # not stored, so the reply is never completed
                await _send_plain(send, 503, b"turn capture unavailable")
                return
        for message in held:
            await send(message)

    def _finish(self, turn: _Turn, request_body: bytes, response: dict, error, scope=None):
        started = time.perf_counter()
        request = _json_body(request_body)
        reply_body = _json_body(bytes(response["body"]))
        user_message = request.get("message")
        reply = reply_body.get("reply")
        raw = {
            "user_message": user_message if isinstance(user_message, str) else "",
            "reply": reply if isinstance(reply, str) else "",
            # ponytail: read once after the turn; two concurrent requests on one
            # conversation_id could interleave here, as they already do in agent.api.
            "messages": _plain(turn.messages or []),
        }
        if error is not None:
            raw["error"] = f"{type(error).__name__}: {error}"
        safe = privacy.process_turn(raw, system_prompt=SYSTEM_PROMPT)
        del raw
        session_id = _session_id(
            reply_body.get("conversation_id") or request.get("conversation_id")
        )
        turn_id = str(uuid.uuid4())
        capture_ms = round((time.perf_counter() - started) * 1000, 1)
        trace_id = self._emit(
            turn, safe, session_id, turn_id, response["status"], error, capture_ms
        )
        calls = [_call_summary(c) for c in turn.calls]
        if self.artifact_path is not None or self.sink is not None:
            record = {
                "turn_id": turn_id,
                "trace_id": trace_id,
                "session_id": session_id,
                "traffic_class": turn.traffic_class,
                "provider": self.provider_label,
                "http_status": response["status"],
                "error_class": type(error).__name__ if error is not None else None,
                "privacy_status": safe.status,
                "privacy_error_class": safe.error_class,
                "flags": safe.flags,
                "capture_ms": capture_ms,
                "calls": calls,
                "payload": safe.payload,
            }
            if self.artifact_path is not None:
                with open(self.artifact_path, "a") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if self.sink is not None:
                self.sink(record, scope)
        log.info(
            "turn traced turn_id=%s trace_id=%s traffic_class=%s http_status=%s privacy=%s "
            "llm_calls=%d tool_calls=%d error_class=%s capture_ms=%.1f",
            turn_id,
            trace_id,
            turn.traffic_class,
            response["status"],
            safe.status,
            sum(c["kind"] == "LLM" for c in turn.calls),
            sum(c["kind"] == "TOOL" for c in turn.calls),
            type(error).__name__ if error is not None else None,
            capture_ms,
        )

    def _emit(self, turn, safe, session_id, turn_id, status, error, capture_ms) -> str:
        ok = safe.status == "ok"
        payload = safe.payload if ok else {}
        messages = payload.get("messages", [])
        common = {Attr.SESSION_ID: session_id} if session_id else {}
        attrs = {
            Attr.OPENINFERENCE_SPAN_KIND: Kind.AGENT.value,
            **common,
            "feedback_loop.turn_id": turn_id,
            "feedback_loop.traffic_class": turn.traffic_class,
            "feedback_loop.provider": self.provider_label,
            "feedback_loop.privacy.status": safe.status,
            "feedback_loop.capture_ms": capture_ms,
            "feedback_loop.llm_calls": sum(c["kind"] == "LLM" for c in turn.calls),
            "feedback_loop.tool_calls": sum(c["kind"] == "TOOL" for c in turn.calls),
            "http.status_code": status or 0,
        }
        if ok:
            attrs[Attr.INPUT_VALUE] = payload["user_message"]
            attrs[Attr.OUTPUT_VALUE] = payload["reply"]
            for key, value in safe.flags.items():
                attrs[f"feedback_loop.privacy.{key}"] = (
                    json.dumps(value) if isinstance(value, dict) else value
                )
        else:
            attrs["feedback_loop.privacy.error_class"] = safe.error_class
        if error is not None:
            attrs["exception.type"] = type(error).__name__
            if ok:
                attrs["exception.message"] = payload["error"]
        root = self.tracer.start_span("agent.turn", start_time=turn.start_ns, attributes=attrs)
        if error is not None or (status or 0) >= 500:
            root.set_status(Status(StatusCode.ERROR))
        parent = trace.set_span_in_context(root)

        llm_calls = [c for c in turn.calls if c["kind"] == "LLM"]
        start = llm_calls[0]["n_messages"] if llm_calls else len(messages)
        uses, results = _tool_blocks(messages, start)
        tool_index = 0
        for call in turn.calls:
            if call["kind"] == "LLM":
                name, attrs = "llm.messages.create", _llm_attrs(call, messages)
            else:
                use = uses[tool_index] if tool_index < len(uses) else None
                result = results[tool_index] if tool_index < len(results) else None
                tool_index += 1
                name, attrs = _tool_attrs(call, use, result)
            span = self.tracer.start_span(
                name, context=parent, start_time=call["start_ns"], attributes={**common, **attrs}
            )
            if call.get("error_class"):
                span.set_attribute("exception.type", call["error_class"])
                span.set_status(Status(StatusCode.ERROR))
            span.end(end_time=call["end_ns"])
        root.end(end_time=turn.end_ns)
        return format(root.get_span_context().trace_id, "032x")


def _llm_attrs(call: dict, messages: list) -> dict:
    attrs = {
        Attr.OPENINFERENCE_SPAN_KIND: Kind.LLM.value,
        Attr.LLM_SYSTEM: "anthropic",
        Attr.LLM_PROVIDER: "anthropic",
        "feedback_loop.requested_model": call["requested_model"],
    }
    if "model" in call:
        attrs.update(
            {
                Attr.LLM_MODEL_NAME: call["model"],
                "feedback_loop.stop_reason": str(call["stop_reason"]),
                Attr.LLM_TOKEN_COUNT_PROMPT: call["input_tokens"],
                Attr.LLM_TOKEN_COUNT_COMPLETION: call["output_tokens"],
                Attr.LLM_TOKEN_COUNT_TOTAL: call["input_tokens"] + call["output_tokens"],
                Attr.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: call["cache_read"],
                Attr.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: call["cache_write"],
            }
        )
    n = call["n_messages"]
    if messages:  # empty when the sanitiser failed: metadata only
        attrs[Attr.INPUT_VALUE] = json.dumps(messages[:n], ensure_ascii=False)
        attrs[Attr.INPUT_MIME_TYPE] = JSON
        if "model" in call and n < len(messages):
            attrs[Attr.OUTPUT_VALUE] = json.dumps(messages[n], ensure_ascii=False)
            attrs[Attr.OUTPUT_MIME_TYPE] = JSON
    return attrs


def _tool_attrs(call: dict, use, result) -> tuple[str, dict]:
    known = call["name"] if call["name"] in TOOL_FUNCTIONS else None
    attrs = {
        Attr.OPENINFERENCE_SPAN_KIND: Kind.TOOL.value,
        Attr.TOOL_NAME: known or "unknown",
        "feedback_loop.tool_error": bool(call.get("tool_error")),
    }
    if use is not None:
        attrs[Attr.INPUT_VALUE] = json.dumps(use.get("input"), ensure_ascii=False)
        attrs[Attr.INPUT_MIME_TYPE] = JSON
    if result is not None and isinstance(result.get("content"), str):
        attrs[Attr.OUTPUT_VALUE] = result["content"]
        attrs[Attr.OUTPUT_MIME_TYPE] = JSON
    return known or "tool.unknown", attrs


def _call_summary(call: dict) -> dict:
    summary = {k: v for k, v in call.items() if k not in ("start_ns", "end_ns", "name")}
    if call["kind"] == "TOOL":
        summary["name"] = call["name"] if call["name"] in TOOL_FUNCTIONS else "unknown"
    summary["duration_ms"] = round((call["end_ns"] - call["start_ns"]) / 1e6, 1)
    return summary


async def _send_plain(send, status: int, body: bytes):
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"text/plain; charset=utf-8")],
        }
    )
    await send({"type": "http.response.body", "body": body})


def instrument(
    tracer_provider, *, provider_label: str, artifact_path=None, sink=None
) -> TracedChat:
    """Wrap the starter's client and tool executor in place and return the traced app.

    Call after `agent.loop.client` is the client to use. Already-wrapped callables are
    not wrapped again. Warms the
    Presidio/spaCy engines first so the first turn does not pay the model load.
    """
    started = time.perf_counter()
    privacy._engines()
    log.info("privacy engines warm in %.0f ms", (time.perf_counter() - started) * 1000)
    # The SDK would log raw request bodies and headers at DEBUG under a root DEBUG config.
    for name in ("anthropic", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    messages = agent.loop.client.messages  # cached_property: one resource per client
    if not hasattr(messages.create, "_feedback_loop"):
        messages.create = _wrap_create(messages.create)
    if not hasattr(agent.loop.execute_tool, "_feedback_loop"):
        agent.loop.execute_tool = _wrap_tool(agent.loop.execute_tool)
    return TracedChat(
        agent.api.app,
        tracer_provider.get_tracer(__name__),
        provider_label=provider_label,
        artifact_path=artifact_path,
        sink=sink,
    )
