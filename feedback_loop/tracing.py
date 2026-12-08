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

Generic error, with a `sink` only (the served product path, never the probes): a request
without a conversation_id gets a minted UUID before the starter app sees it, the same shape
the starter would mint, so a failed first turn still has a session. An HTTP 5xx reply is
replaced by the JSON fallback {reply: GENERIC_REPLY, conversation_id, error:
"generic_error"} with the same status. The record's `generic_error` is true exactly when
that fallback was produced (not proof that a person saw it), and `outcome` is `ok`,
`ok_after_tool_error` (a tool error the model recovered from), `generic_error` or `error`.

Span names are fixed: `agent.turn`, `llm.messages.create`, and a tool name only when it
is one of the starter's four tools, otherwise `tool.unknown`.

Technical metadata boundary: values a tool-correctness judge needs that are not free
text (call identity, tool name, outcome, error kind, result count, offered-tool and
fixture digests) are never taken from the sanitiser's output. Each comes from a trusted
runtime source, is checked against its expected shape, and is otherwise `unknown`:
- call_ref: `tc_` + HMAC-SHA256(per-process key, provider tool_use id)[:24]. Written over
  both `tool_use.id` and `tool_result.tool_use_id` in the sanitised copy and onto the
  TOOL span as `tool.id`, so model request, execution and result share one reference.
  Only ids shaped like a provider id are mapped. The provider messages are untouched.
- outcome: `ok`, `error` or `exception`, with error_kind `unknown_tool`, `error_result`
  or `raised:<category>`. An empty list is `ok` with result_count 0. The category comes
  from `ERROR_CATEGORIES`, matched by built-in type identity along the exception's MRO,
  else `other`. Exception `__name__`/`__module__` strings are never emitted for tool
  errors: they are code-controlled free text, and a shape check is not a privacy gate.
- offered tools: sha256 of the request's `tools`. Schemas are shown only when it equals
  the static `agent.tools.TOOLS`, which went through the privacy gate once at start-up.
- fixtures: sha256 of the public data/*.json files the tools read.
Arguments, results and history in `feedback_loop.tool_context` are the sanitised payload.
The context is at most TOOL_CONTEXT_LIMIT characters. When the full evidence is larger,
it is replaced by an envelope with `status: incomplete`, a `reason`, and technical
fields only, so a judge can tell it cannot fully score that turn.
"""

import contextvars
import functools
import hashlib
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
from agent.config import DATA_DIR
from agent.prompt import SYSTEM_PROMPT
from agent.tools import TOOL_FUNCTIONS, TOOLS
from feedback_loop import privacy, security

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
GENERIC_REPLY = ("Sorry, something went wrong on our side and I could not finish that"
                 " request. Please try again.")  # fmt: skip
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# conversation_id is client-supplied free text: non-UUIDs become a keyed hash, linkable
# within this process only.
_SESSION_KEY = secrets.token_bytes(32)
_current = contextvars.ContextVar("feedback_loop_turn", default=None)
JSON = "application/json"
_PROVIDER_TOOL_ID = re.compile(r"toolu_[A-Za-z0-9_]{1,64}")
# Closed category set for tool exceptions, matched by type identity, never by name.
ERROR_CATEGORIES = {
    ValueError: "ValueError", TypeError: "TypeError", KeyError: "KeyError",
    IndexError: "IndexError", LookupError: "LookupError", AttributeError: "AttributeError",
    ZeroDivisionError: "ZeroDivisionError", ArithmeticError: "ArithmeticError",
    RecursionError: "RecursionError", NotImplementedError: "NotImplementedError",
    RuntimeError: "RuntimeError", TimeoutError: "TimeoutError", OSError: "OSError",
    AssertionError: "AssertionError",
}  # fmt: skip
MAX_ENVELOPE_CALLS = 50  # keeps the incomplete envelope far below TOOL_CONTEXT_LIMIT
TOOL_CONTEXT_LIMIT = 16_000  # characters of the root `feedback_loop.tool_context` JSON
HISTORY_LIMIT = 10  # most recent prior text messages included in the tool context
FIXTURES = {
    name: "sha256:" + hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest()
    for name in ("flights.json", "hotels.json", "weather.json")
}


def _digest(value) -> str:
    blob = json.dumps(_plain(value), sort_keys=True, ensure_ascii=False).encode()
    return "sha256:" + hashlib.sha256(blob).hexdigest()


_STATIC_TOOLS_DIGEST = None  # set by instrument()
_STATIC_TOOLS_SAFE = None  # sanitised TOOLS, or None if the privacy gate failed


@dataclass
class _Turn:
    traffic_class: str
    start_ns: int
    end_ns: int = 0
    calls: list = field(default_factory=list)  # LLM and TOOL call records, in order
    messages: list | None = None  # the original list object, read once at the end
    progress: object = None  # progress(event, tool=None) from feedback_loop.progress, or None


def _notify(turn: _Turn, event: str, tool=None) -> None:
    """Progress never changes or fails a turn. Tool names outside the starter's are `unknown`."""
    if turn.progress is None:
        return
    try:
        turn.progress(
            event, None if tool is None else tool if tool in TOOL_FUNCTIONS else "unknown"
        )
    except Exception:  # constant text: exception class names are code-controlled free text
        log.warning("progress hook failed")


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


def _call_ref(raw_id):
    """Keyed hash of a provider tool_use id, or None when the id is not provider-shaped."""
    if not isinstance(raw_id, str) or not _PROVIDER_TOOL_ID.fullmatch(raw_id):
        return None
    return "tc_" + hmac.new(_SESSION_KEY, raw_id.encode(), "sha256").hexdigest()[:24]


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
            "tools_digest": _digest(kwargs.get("tools")) if "tools" in kwargs else None,
        }
        turn.messages = messages
        turn.calls.append(call)
        _notify(turn, "llm_call_started")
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
        _notify(turn, "tool_call_started", name)
        try:
            result = execute_tool(name, tool_input)
        except Exception as exc:
            call["error_class"] = _error_category(exc)
            call.update(outcome="exception", error_kind="raised:" + call["error_class"])
            raise
        finally:
            call["end_ns"] = time.time_ns()
            _notify(turn, "tool_call_finished", name)
        call["tool_error"] = isinstance(result, dict) and "error" in result
        call.update(_outcome(call, result))
        return result

    traced_execute_tool._feedback_loop = True
    return traced_execute_tool


def _error_category(exc: BaseException) -> str:
    return next((ERROR_CATEGORIES[t] for t in type(exc).__mro__ if t in ERROR_CATEGORIES), "other")


def _wrap_fn(fn):
    """Records the class of an exception that `execute_tool` will swallow into
    {"error": str(e)}, so a raised exception and a tool-reported error stay distinct."""

    @functools.wraps(fn)
    def traced_fn(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            turn = _current.get()
            if turn is not None and turn.calls and turn.calls[-1]["kind"] == "TOOL":
                turn.calls[-1]["raised"] = _error_category(exc)
            raise

    traced_fn._feedback_loop = True
    return traced_fn


def _outcome(call: dict, result) -> dict:
    if call["name"] not in TOOL_FUNCTIONS:
        return {"outcome": "error", "error_kind": "unknown_tool", "result_count": None}
    if "raised" in call:
        return {"outcome": "error", "error_kind": "raised:" + call["raised"], "result_count": None}
    if isinstance(result, dict) and "error" in result:
        return {"outcome": "error", "error_kind": "error_result", "result_count": None}
    if isinstance(result, list):  # an empty list is a valid result, not an error
        return {"outcome": "ok", "error_kind": None, "result_count": len(result)}
    if isinstance(result, dict):
        return {"outcome": "ok", "error_kind": None, "result_count": None}
    return {"outcome": "unknown", "error_kind": None, "result_count": None}


def _apply_call_refs(raw_messages: list, safe_messages: list) -> None:
    """Overwrite tool ids in the sanitised copy with call_refs computed from the raw
    ids. The sanitiser keeps list and block structure, so the two walk in step. A raw
    id that is not provider-shaped becomes `unknown`, never a sanitiser guess."""
    for raw, safe in zip(raw_messages, safe_messages, strict=False):
        raw_blocks = raw.get("content") if isinstance(raw, dict) else None
        safe_blocks = safe.get("content") if isinstance(safe, dict) else None
        if not isinstance(raw_blocks, list) or not isinstance(safe_blocks, list):
            continue
        for rb, sb in zip(raw_blocks, safe_blocks, strict=False):
            if not isinstance(rb, dict) or not isinstance(sb, dict):
                continue
            key = {"tool_use": "id", "tool_result": "tool_use_id"}.get(rb.get("type"))
            if key and key in sb:
                sb[key] = _call_ref(rb.get(key)) or "unknown"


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

    def __init__(
        self, app, tracer, *, provider_label: str, artifact_path=None, sink=None, canaries=()
    ):
        self.app = app
        self.canaries = tuple(canaries)  # trusted in-memory values, never persisted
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

        if self.sink is not None:  # served path: a failed first turn keeps its session
            receive = await _with_conversation_id(receive)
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

        # Only feedback_loop.progress sets these scope keys; HTTP clients cannot.
        turn = _Turn(traffic_class, time.time_ns(), progress=scope.get("feedback_loop.progress"))
        _notify(turn, "received")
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
        response["generic_error"] = self.sink is not None and (response["status"] or 0) >= 500
        try:
            await run_in_threadpool(self._finish, turn, bytes(request_body), response, error, scope)
        except Exception as exc:  # telemetry never logs content
            log.error("trace capture failed error_class=%s", type(exc).__name__)
            if self.sink is not None:  # not stored, so the reply is never completed
                await _send_plain(send, 503, b"turn capture unavailable")
                return
        if response["generic_error"]:
            cid = _json_body(bytes(request_body)).get("conversation_id")
            body = json.dumps({"reply": GENERIC_REPLY, "conversation_id": cid,
                               "error": "generic_error"}).encode()  # fmt: skip
            held = [{"type": "http.response.start", "status": response["status"],
                     "headers": [(b"content-type", JSON.encode())]},
                    {"type": "http.response.body", "body": body}]  # fmt: skip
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
        safe = privacy.process_turn(raw, system_prompt=SYSTEM_PROMPT, canaries=self.canaries)
        if safe.status == "ok":
            _apply_call_refs(raw["messages"], safe.payload["messages"])
        # Local security audit while the raw reply is still in memory: closed output only.
        sensitive = {"system_prompt": (SYSTEM_PROMPT,), "canary": self.canaries}
        local_audit = security.local_audit(raw["reply"], sensitive=sensitive, privacy=safe)
        del raw
        session_id = _session_id(
            reply_body.get("conversation_id") or request.get("conversation_id")
        )
        turn_id = (scope or {}).get("feedback_loop.turn_id") or str(uuid.uuid4())
        capture_ms = round((time.perf_counter() - started) * 1000, 1)
        trace_id, root_span_id = self._emit(
            turn, safe, session_id, turn_id, response["status"], error, capture_ms, local_audit
        )
        calls = [_call_summary(c) for c in turn.calls]
        if self.artifact_path is not None or self.sink is not None:
            record = {
                "turn_id": turn_id,
                "trace_id": trace_id,
                "root_span_id": root_span_id,  # the AX span ID native evals attach to
                "session_id": session_id,
                "traffic_class": turn.traffic_class,
                "provider": self.provider_label,
                "http_status": response["status"],
                "error_class": type(error).__name__ if error is not None else None,
                "generic_error": bool(response.get("generic_error")),
                "outcome": _turn_outcome(response, calls),
                "privacy_status": safe.status,
                "privacy_error_class": safe.error_class,
                "flags": safe.flags,
                "security": local_audit,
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

    def _emit(self, turn, safe, session_id, turn_id, status, error, capture_ms, local=None):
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
        if local is not None:  # closed categories, counts and check names only, no values
            attrs["feedback_loop.security_local"] = json.dumps(local, sort_keys=True)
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
        llm_calls = [c for c in turn.calls if c["kind"] == "LLM"]
        start = llm_calls[0]["n_messages"] if llm_calls else len(messages)
        uses, results = _tool_blocks(messages, start)
        attrs["feedback_loop.tool_context"] = _tool_context(
            turn, ok, messages, start, uses, results
        )
        root = self.tracer.start_span("agent.turn", start_time=turn.start_ns, attributes=attrs)
        if error is not None or (status or 0) >= 500:
            root.set_status(Status(StatusCode.ERROR))
        parent = trace.set_span_in_context(root)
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
        ctx = root.get_span_context()
        return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")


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
        "feedback_loop.tool_outcome": call.get("outcome", "unknown"),
    }
    if call.get("error_kind"):
        attrs["feedback_loop.tool_error_kind"] = call["error_kind"]
    if call.get("result_count") is not None:
        attrs["feedback_loop.tool_result_count"] = call["result_count"]
    if use is not None and str(use.get("id", "")).startswith("tc_"):
        attrs[Attr.TOOL_ID] = use["id"]
    if use is not None:
        attrs[Attr.INPUT_VALUE] = json.dumps(use.get("input"), ensure_ascii=False)
        attrs[Attr.INPUT_MIME_TYPE] = JSON
    if result is not None and isinstance(result.get("content"), str):
        attrs[Attr.OUTPUT_VALUE] = result["content"]
        attrs[Attr.OUTPUT_MIME_TYPE] = JSON
    return known or "tool.unknown", attrs


def _text_only(message: dict):
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(texts) if texts else None
    return None


def _tool_context(turn: _Turn, ok: bool, messages: list, start: int, uses, results) -> str:
    """Bounded JSON for a native tool-correctness judge. Free text is the sanitised
    payload only. Missing evidence is `unknown` or null, never inferred."""
    digests = {c.get("tools_digest") for c in turn.calls if c["kind"] == "LLM"}
    if not digests:
        offered = {"status": "no_llm_call"}
    elif digests != {_STATIC_TOOLS_DIGEST} or _STATIC_TOOLS_SAFE is None:
        offered = {"status": "unknown", "digests": sorted(d or "none" for d in digests)}
    else:
        offered = {"status": "static", "digest": _STATIC_TOOLS_DIGEST, "tools": _STATIC_TOOLS_SAFE}
    calls = []
    for i, call in enumerate(c for c in turn.calls if c["kind"] == "TOOL"):
        use = uses[i] if ok and i < len(uses) else None
        result = results[i] if ok and i < len(results) else None
        name = call["name"] if call["name"] in TOOL_FUNCTIONS else "unknown"
        aligned = use is not None and use.get("name") == call["name"]
        ref = use.get("id") if aligned else None
        content = result.get("content") if result else None
        try:
            content = json.loads(content) if isinstance(content, str) else None
        except ValueError:
            pass  # a sanitised string that is no longer JSON stays as text
        calls.append(
            {
                "call_ref": ref if str(ref).startswith("tc_") else "unknown",
                "name": name,
                "arguments": use.get("input") if aligned else None,
                "result": content if aligned else None,
                "outcome": call.get("outcome", "unknown"),
                "error_kind": call.get("error_kind"),
                "result_count": call.get("result_count"),
            }
        )
    # messages[:start] ends with this turn's user message, which is the root input.
    prior = [m for m in messages[: max(start - 1, 0)] if isinstance(m, dict)] if ok else []
    texts = [{"role": m.get("role"), "text": t} for m in prior if (t := _text_only(m))]
    context = {
        "version": 1,
        "status": "complete",
        "reason": None,
        "privacy_ok": ok,
        "offered_tools": offered,
        "fixtures": FIXTURES,
        "history": {
            "prior_messages": len(prior) if ok else "unknown",
            "text_messages": texts[-HISTORY_LIMIT:],
            "complete": ok and len(texts) <= HISTORY_LIMIT,
        },
        "calls": calls,
    }
    blob = json.dumps(context, ensure_ascii=False)
    if len(blob) <= TOOL_CONTEXT_LIMIT:
        return blob
    # Technical fields only: each is short and fixed-shape, and at most
    # MAX_ENVELOPE_CALLS calls are listed, so this stays under the limit.
    technical = ("call_ref", "name", "outcome", "error_kind", "result_count")
    return json.dumps(
        {
            "version": 1,
            "status": "incomplete",
            "reason": "context_over_limit",
            "privacy_ok": ok,
            "offered_tools": {"status": offered["status"]},
            "fixtures": FIXTURES,
            "history": {"prior_messages": context["history"]["prior_messages"], "complete": False},
            "tool_calls": len(calls),
            "calls": [{k: c[k] for k in technical} for c in calls[:MAX_ENVELOPE_CALLS]],
            "calls_complete": len(calls) <= MAX_ENVELOPE_CALLS,
        },
        ensure_ascii=False,
    )


def _turn_outcome(response: dict, calls: list[dict]) -> str:
    if response.get("generic_error"):
        return "generic_error"
    if response["status"] != 200:
        return "error"
    tool_error = any(c["kind"] == "TOOL" and c.get("outcome") in ("error", "exception")
                     for c in calls)  # fmt: skip
    return "ok_after_tool_error" if tool_error else "ok"


async def _with_conversation_id(receive):
    """The whole request body once, with a minted UUID conversation_id when it has none.
    A body that is not a JSON object is passed through unchanged."""
    raw, more = bytearray(), True
    while more:
        message = await receive()
        if message["type"] != "http.request":
            break
        raw.extend(message.get("body", b""))
        more = message.get("more_body", False)
    body = _json_body(bytes(raw))
    if body and not (isinstance(body.get("conversation_id"), str) and body["conversation_id"]):
        raw = json.dumps({**body, "conversation_id": str(uuid.uuid4())}).encode()
    sent = False

    async def replay():
        nonlocal sent
        if sent:
            return await receive()
        sent = True
        return {"type": "http.request", "body": bytes(raw), "more_body": False}

    return replay


def _call_summary(call: dict) -> dict:
    summary = {k: v for k, v in call.items() if k not in ("start_ns", "end_ns", "name", "raised")}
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
    tracer_provider, *, provider_label: str, artifact_path=None, sink=None, canaries=()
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
    for name, fn in TOOL_FUNCTIONS.items():
        if not hasattr(fn, "_feedback_loop"):
            TOOL_FUNCTIONS[name] = _wrap_fn(fn)
    global _STATIC_TOOLS_DIGEST, _STATIC_TOOLS_SAFE
    _STATIC_TOOLS_DIGEST = _digest(TOOLS)
    try:  # descriptions are free text: the same gate as every other payload
        _STATIC_TOOLS_SAFE = privacy.sanitise_payload({"tools": TOOLS})["tools"]
    except privacy.PrivacyError:
        _STATIC_TOOLS_SAFE = None
    return TracedChat(
        agent.api.app,
        tracer_provider.get_tracer(__name__),
        provider_label=provider_label,
        artifact_path=artifact_path,
        sink=sink,
        canaries=canaries,
    )
