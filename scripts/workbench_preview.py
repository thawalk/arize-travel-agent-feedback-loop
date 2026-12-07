"""Standalone localhost preview of the read-only workbench against one SQLite store.

  workbench_preview.py --db PATH --source live|control|development [--port N] [--fixture-progress]

Binds 127.0.0.1 only. The DB is opened read-only per request. `--source` is required
because the DB does not record whether it holds live or CONTROL data.
`--fixture-progress` serves a fixed, labelled FIXTURE event sequence (no timers) so the
progress panel can be checked before the core service supplies real events.
"""

import argparse
import sys
from pathlib import Path

FIXTURE_EVENTS = (  # labelled fixture, fixed timestamps, never a real turn
    {"event": "received", "at": "2026-01-01T00:00:00.000+00:00"},
    {"event": "llm_call_started", "at": "2026-01-01T00:00:00.010+00:00"},
    {"event": "tool_call_started", "at": "2026-01-01T00:00:01.000+00:00", "tool": "search_hotels"},
    {"event": "tool_call_finished", "at": "2026-01-01T00:00:01.020+00:00", "tool": "search_hotels"},
    {"event": "llm_call_started", "at": "2026-01-01T00:00:01.030+00:00"},
    {"event": "reply_ready", "at": "2026-01-01T00:00:02.500+00:00"},
)


async def fixture_progress(turn_id: str):
    for event in FIXTURE_EVENTS:
        yield event


def build_app(db: Path, source: str, fixture: bool):
    from fastapi import FastAPI

    from feedback_loop.workbench import make_router

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(make_router(
        db, source=source, progress=fixture_progress if fixture else None,
        progress_label="fixture" if fixture else "integrated"))  # fmt: skip
    return app


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--source", choices=["live", "control", "development"], required=True)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--fixture-progress", action="store_true")
    args = parser.parse_args(argv)
    if not args.db.is_file():
        parser.error(f"--db {args.db} is not a file. Pass an existing store SQLite file.")
    import uvicorn

    app = build_app(args.db, args.source, args.fixture_progress)
    print(f"workbench: http://127.0.0.1:{args.port}/ops/ source={args.source}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
