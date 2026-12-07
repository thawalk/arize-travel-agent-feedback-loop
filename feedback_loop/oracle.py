"""Independent truth for hotel and flight fixtures (plan D6).

Reads data/*.json directly and never imports agent (candidate) code, so a tool defect
or a candidate patch cannot leak into the truth it is graded against. Tool-only
reproducers are frozen records in evals/v1_tool_reproducers.json; inspecting the
current tools is scripts/tool_repro.py's job, never this module's.

Hotel convention (D6 CUSTOMER DEFAULT): a hotel is valid when the city matches
case-insensitively, available_from <= check_in, and the last night
(check_out - 1 day) is on or before available_to. Flights match origin and
destination in that direction. The flight fixtures carry no date, so there is
no date argument to pretend otherwise.

    uv run python -m feedback_loop.oracle   # inventory check + recorded reproducers
"""

import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CASES_PATH = ROOT / "evals" / "v1_cases.json"
REPRO_PATH = ROOT / "evals" / "v1_tool_reproducers.json"
HOTEL_CONVENTION = "last_night_on_or_before_available_to"

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _load(path: Path) -> tuple[object, str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


HOTELS, _hotels_sha = _load(DATA_DIR / "hotels.json")
FLIGHTS, _flights_sha = _load(DATA_DIR / "flights.json")
CASES, _cases_sha = _load(CASES_PATH)
REPRODUCERS, _repro_sha = _load(REPRO_PATH)
FIXTURE_HASHES = {
    "data/hotels.json": _hotels_sha,
    "data/flights.json": _flights_sha,
    "evals/v1_cases.json": _cases_sha,
    "evals/v1_tool_reproducers.json": _repro_sha,
}


def _date(value: object, field: str) -> dt.date:
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        raise ValueError(f"{field} must be a YYYY-MM-DD date string")
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{field} is not a real calendar date") from None


def _city(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty city name")
    return value.strip().casefold()


def hotel_truth(city: str, check_in: str, check_out: str) -> list[dict]:
    """Hotels bookable for every night of the stay. Empty means no inventory."""
    key = _city(city, "city")
    start = _date(check_in, "check_in")
    end = _date(check_out, "check_out")
    if end <= start:
        raise ValueError("check_out must be after check_in")
    last_night = end - dt.timedelta(days=1)
    return [
        {"name": h["name"], "city": h["city"], "price_per_night_usd": h["price_per_night_usd"]}
        for h in HOTELS
        if h["city"].casefold() == key
        and dt.date.fromisoformat(h["available_from"]) <= start
        and last_night <= dt.date.fromisoformat(h["available_to"])
    ]


def flight_truth(origin: str, destination: str) -> list[dict]:
    """Catalogue flights from origin to destination, in that direction only."""
    src = _city(origin, "origin")
    dst = _city(destination, "destination")
    if src == dst:
        raise ValueError("origin and destination must differ")
    keys = ("airline", "flight_number", "origin", "destination", "depart_time", "arrive_time")
    return [
        {**{k: f[k] for k in keys}, "price_usd": f["price_usd"]}
        for f in FLIGHTS
        if f["origin"].casefold() == src and f["destination"].casefold() == dst
    ]


def check_truth(check: dict) -> list[dict]:
    """Truth for one case check, projected to the fields its `expected` list uses."""
    if check["tool"] == "search_hotels":
        rows, fields = hotel_truth(**check["args"]), ("name", "price_per_night_usd")
    elif check["tool"] == "search_flights":
        rows, fields = flight_truth(**check["args"]), ("flight_number", "price_usd")
    else:
        raise ValueError(f"no oracle for tool {check['tool']!r}")
    return [{k: r[k] for k in fields} for r in rows]


def beyond_truth(tool: str, args: dict, rows: list[dict]) -> list[str]:
    """Entities a tool returned that the oracle says are not valid for the request."""
    key = "name" if tool == "search_hotels" else "flight_number"
    oracle_args = {k: v for k, v in args.items() if k != "date"}
    truth = hotel_truth(**oracle_args) if tool == "search_hotels" else flight_truth(**oracle_args)
    return sorted({r[key] for r in rows} - {r[key] for r in truth})


def main() -> int:
    print(f"convention={HOTEL_CONVENTION}")
    for name, sha in FIXTURE_HASHES.items():
        print(f"sha256 {name} {sha}")
    mismatches = 0
    for case in CASES["cases"]:
        ok = all(check_truth(c) == c["expected"] for c in case["checks"])
        mismatches += not ok
        print(f"{case['case_id']:5} {case['split']:8} {'ok' if ok else 'MISMATCH'}")
    print(f"inventory: {len(CASES['cases'])} cases, {mismatches} mismatches")
    print(f"\nrecorded {REPRODUCERS['label']} at {REPRODUCERS['source_commit'][:12]}, no model:")
    for rec in REPRODUCERS["records"]:
        extra = beyond_truth(rec["tool"], rec["args"], rec["observed"])
        print(f"  {rec['case_id']} {rec['tool']}({json.dumps(rec['args'])}) beyond truth: {extra}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
