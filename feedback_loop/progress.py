"""Turn progress for the local demo (plan D11): `POST /chat/async` and its event stream.

`ProgressHub` keeps events in this one process's memory only. Nothing is durable, so a
restart, TTL expiry or eviction makes a turn `unknown`, never a guessed state. Limits:
at most MAX_TURNS turns, MAX_EVENTS events per turn and TTL_S seconds after a turn ends.
When every slot holds a running turn, `/chat/async` answers 503 rather than evict one.

Events come only from the tracing wrapper hooks (`received`, `llm_call_started`,
`tool_call_started`, `tool_call_finished`) and from the end of the traced `/chat` call
(`reply_ready` for HTTP 200 after the durable sink returned, else `failed`). An event
carries its name, a timestamp and, for tool events, a starter tool name or `unknown`.
No arguments, results, message text, headers or keys.

`make_app(traced, hub)` serves:
- `POST /chat/async`: same body as `/chat`, sent through the same `TracedChat` app, so
  privacy capture and the durable turn still happen before the reply is released. Returns
  202 with the `turn_id` the durable record will carry.
- `GET /turns/{turn_id}/events`: server-sent events, replayed from the start.
- `GET /turns/{turn_id}`: `running`, `failed` with the HTTP status (plus the generic
  fallback reply and conversation_id when the served app produced one), or the reply.
Every other request goes to `traced` unchanged, including the blocking `/chat`.
"""

import asyncio
import datetime as dt
import json
import threading
import time
import uuid
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException, Request

from feedback_loop import workbench

MAX_TURNS = 256
MAX_EVENTS = 200
TTL_S = 900.0
POLL_S = 0.05  # ponytail: subscribers poll the in-memory list, a condition per turn if load matters


@dataclass
class _Entry:
    events: list = field(default_factory=list)
    truncated: bool = False
    done_at: float | None = None
    http_status: int | None = None
    reply: dict | None = None


class ProgressHub:
    def __init__(self, max_turns=MAX_TURNS, max_events=MAX_EVENTS, ttl_s=TTL_S):
        self.max_turns, self.max_events, self.ttl_s = max_turns, max_events, ttl_s
        self.turns: dict[str, _Entry] = {}
        self.lock = threading.Lock()  # hooks run on threadpool threads

    def open(self, turn_id: str) -> bool:
        now = time.monotonic()
        with self.lock:
            for k in [
                k for k, e in self.turns.items() if e.done_at and now - e.done_at > self.ttl_s
            ]:
                del self.turns[k]
            if len(self.turns) >= self.max_turns:
                ended = [k for k, e in self.turns.items() if e.done_at]
                if not ended:
                    return False
                del self.turns[min(ended, key=lambda k: self.turns[k].done_at)]
            self.turns[turn_id] = _Entry()
            return True

    def emit(self, turn_id: str, event: str, tool: str | None = None) -> None:
        with self.lock:
            e = self.turns.get(turn_id)
            if e is None or e.done_at:
                return
            if len(e.events) >= self.max_events:
                e.truncated = True
                return
            item = {
                "event": event,
                "at": dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds"),
            }
            if tool:
                item["tool"] = tool
            e.events.append(item)

    def finish(self, turn_id: str, http_status: int | None, body: bytes) -> None:
        ok = http_status == 200
        self.emit(turn_id, "reply_ready" if ok else "failed")
        reply = None
        try:
            parsed = json.loads(body)
            if ok or parsed.get("error") == "generic_error":  # the served fallback reply
                reply = {k: parsed[k] for k in ("reply", "conversation_id")}
                reply |= {} if ok else {"error": "generic_error"}
        except (ValueError, KeyError, TypeError, AttributeError):
            reply = None
        with self.lock:
            e = self.turns.get(turn_id)
            if e is not None:
                e.http_status, e.reply, e.done_at = http_status, reply, time.monotonic()

    def result(self, turn_id: str) -> dict | None:
        with self.lock:
            e = self.turns.get(turn_id)
            if e is None:
                return None
            if not e.done_at:
                return {"status": "running"}
            if e.reply is None or e.http_status != 200:
                return {"status": "failed", "http_status": e.http_status, **(e.reply or {})}
            return {"status": "done", **e.reply}

    async def events(self, turn_id: str):
        """The workbench `ProgressAdapter`: replay, then follow until the turn ends."""
        sent = 0
        deadline = time.monotonic() + self.ttl_s
        while time.monotonic() < deadline:
            with self.lock:
                e = self.turns.get(turn_id)
                new = list(e.events[sent:]) if e else []
                done, truncated = (bool(e.done_at), e.truncated) if e else (False, False)
            if e is None:  # never seen here, expired, evicted or the process restarted
                yield {"event": "unknown", "reason": "not_in_memory"}
                return
            for item in new:
                yield item
            sent += len(new)
            if truncated:
                yield {"event": "unknown", "reason": "events_truncated"}
                return
            if done:
                return
            await asyncio.sleep(POLL_S)
        yield {"event": "unknown", "reason": "stream_timeout"}


def make_app(traced, hub: ProgressHub, ops_router=None):
    api = FastAPI(title="Travel Agent async chat")
    tasks: set = set()

    async def run(scope, body: bytes, turn_id: str):
        response = {"status": None, "body": bytearray()}
        delivered = False

        async def receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            await asyncio.Future()  # no disconnect: the async turn outlives its 202

        async def send(message):
            if message["type"] == "http.response.start":
                response["status"] = message["status"]
            elif message["type"] == "http.response.body":
                response["body"].extend(message.get("body", b""))

        try:
            await traced(scope, receive, send)
        except Exception:  # TracedChat already logs IDs only, the turn simply failed
            response["status"] = response["status"] or 500
        hub.finish(turn_id, response["status"], bytes(response["body"]))

    @api.post("/chat/async", status_code=202)
    async def chat_async(request: Request):
        body = await request.body()
        turn_id = str(uuid.uuid4())
        if not hub.open(turn_id):
            raise HTTPException(503, "progress memory is full of running turns, retry later")
        keep = ("type", "asgi", "http_version", "scheme", "server", "client", "headers")
        scope = {k: request.scope[k] for k in keep if k in request.scope}
        scope.update(method="POST", path="/chat", raw_path=b"/chat", query_string=b"")
        scope.update(root_path="", state={})
        scope["feedback_loop.turn_id"] = turn_id
        scope["feedback_loop.progress"] = lambda ev, tool=None: hub.emit(turn_id, ev, tool)
        task = asyncio.create_task(run(scope, body, turn_id))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return {"turn_id": turn_id, "events": f"/turns/{turn_id}/events",
                "result": f"/turns/{turn_id}"}  # fmt: skip

    @api.get("/turns/{turn_id}/events")
    async def turn_events(turn_id: str):
        return workbench.progress_stream(hub.events, turn_id, "integrated")

    @api.get("/turns/{turn_id}")
    def turn_result(turn_id: str):
        out = hub.result(turn_id)
        if out is None:
            raise HTTPException(404, "unknown turn: never started here, expired or evicted")
        return out

    if ops_router is not None:
        api.include_router(ops_router)

    async def app(scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] == "http" and (
            path == "/chat/async" or path.startswith(("/turns/", "/ops/")) or path == "/ops"
        ):
            return await api(scope, receive, send)
        return await traced(scope, receive, send)

    return app
