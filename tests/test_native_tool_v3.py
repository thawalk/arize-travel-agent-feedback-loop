"""Versioned native tool-judge contracts and public reference provenance, no model calls."""

import hashlib
import json
from pathlib import Path
from string import Formatter

import pytest

from feedback_loop import native_quality as nq

ROOT = Path(__file__).resolve().parents[1]


def config(specs):
    return json.dumps(
        {
            "schema": "native_live_tasks.v1",
            "project": nq.SOURCE_PROJECT,
            "space": "S",
            "setup_cutoff": "2026-01-01T00:00:00Z",
            "filter": "root",
            "continuous": True,
            "families": [
                {
                    "family": family,
                    "eval_name": spec["eval_name"],
                    "evaluator_id": "RXZhbHVhdG9y",
                    "task_id": f"T25saW5lVGFzaz{i}",
                    "evaluator_version_id": spec["evaluator_version_id"],
                    "label_map": {k: v[1] for k, v in spec["labels"].items()},
                    "column_mappings": spec["column_mappings"],
                    "requested_model": "claude-opus-5-5",
                }
                for i, (family, spec) in enumerate(specs.items())
            ],
        }
    )


def test_old_v2_config_and_unchanged_family_results_remain_valid(monkeypatch):
    assert nq.load_config(config(nq.V2))["version"] == "v2"
    assert nq.V2["tool_correctness"]["eval_name"] == "tool_correctness_ctx_v2_dev"
    assert (
        nq.V2["tool_correctness"]["evaluator_version_id"] == "RXZhbHVhdG9yVmVyc2lvbjo0NDQ0NzpvbDlR"
    )
    monkeypatch.setattr(nq, "ACTIVE", "v3")
    rows = []
    for family in ("security", "helpfulness", "clarification"):
        assert nq.contract(family, "v3") == nq.contract(family, "v2")
        rows.append(
            {
                "turn_id": "t",
                "family": family,
                "kind": nq.KIND,
                "contract_sha256": nq.contract(family, "v2"),
                "label": "PASS",
                "coverage_complete": 1,
                "evidence_at": "2026-12-09T00:00:00+00:00",
            }
        )
    current = nq.select_current(rows)
    assert len(current) == 3 and all(row["label"] == "PASS" for row in current.values())
    assert nq.contract("tool_correctness", "v3") != nq.contract("tool_correctness", "v2")


def test_unpublished_tool_version_cannot_be_loaded(monkeypatch):
    monkeypatch.setitem(nq.V3["tool_correctness"], "evaluator_version_id", None)
    with pytest.raises(nq.ConfigError):
        nq.load_config(config(nq.V3))


def test_public_route_snapshot_and_prompt_have_exact_provenance():
    reference = json.loads((ROOT / "evals/native/tool_correctness_ctx_v3_routes.json").read_text())
    source = (ROOT / reference["source_path"]).read_bytes()
    assert hashlib.sha256(source).hexdigest() == reference["source_sha256"]
    routes = [
        {k: row[k] for k in ("flight_number", "origin", "destination")}
        for row in json.loads(source)
    ]
    assert reference["routes"] == routes
    canonical = json.dumps(routes, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == reference["reference_sha256"]
    template = (ROOT / "evals/native/tool_correctness_ctx_v3_dev.txt").read_text()
    assert (
        hashlib.sha256(template.encode()).hexdigest()
        == nq.V3["tool_correctness"]["template_sha256"]
    )
    fields = {name for _, name, _, _ in Formatter().parse(template) if name}
    assert fields == {"input", "output", "tool_context"}
    assert next(row for row in routes if row["flight_number"] == "NH 105") == {
        "flight_number": "NH 105",
        "origin": "Los Angeles",
        "destination": "Tokyo",
    }


def test_new_tool_pin_loads_with_unchanged_other_family_pins(monkeypatch):
    loaded = nq.load_config(config(nq.V3))
    assert loaded["version"] == "v3" and set(loaded["families"]) == set(nq.V2)
    assert nq.load_config(config(nq.V2))["version"] == "v2"
    one_tool = {"tool_correctness": nq.V3["tool_correctness"]}
    one_config = json.loads(config(one_tool))
    one_config["continuous"] = False
    assert nq.load_config(json.dumps(one_config))["version"] == "v3"
    monkeypatch.setattr(nq, "ACTIVE", "v3")
    assert nq.active_spec("tool_correctness")["eval_name"] == "tool_correctness_ctx_v3_dev"
