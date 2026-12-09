"""Public grading outcomes and aggregate counts for the workbench and repair reports."""


def grade_summary(body):
    """Only counts can leave the sealed grader. Protected case IDs and text stay private."""
    outcome = body.get("verdict")
    reasons = body.get("blocking_reasons") or []
    if outcome == "ACCEPT":
        result = "Passed"
    elif outcome == "REJECT" or any(
        r.startswith(("pass_count_drop:", "refusal_regression:"))
        or (r.startswith("boundary_inclusion:") and "boundary_batch_cardinality" not in reasons)
        or r == "unit_failed"
        or (
            r == "regression_not_base_fail_candidate_pass"
            and body.get("regression", {}).get("candidate") == "failed"
        )
        for r in reasons
    ):
        result = "Failed"
    elif reasons and all(r.startswith("inconclusive:") for r in reasons):
        result = "Inconclusive"
    elif reasons and any(r.startswith("target_not_fixed:") for r in reasons):
        row = body.get("per_case", {}).get(body.get("target_case"), {}).get("candidate", {})
        comparable = all(type(row.get(k)) is int for k in ("passes", "inconclusive", "repeats"))
        if comparable and row["passes"] + row["inconclusive"] < row["repeats"]:
            result = "Failed"
        elif (
            comparable
            and row["inconclusive"]
            and all(r.startswith(("inconclusive:", "target_not_fixed:")) for r in reasons)
        ):
            result = "Inconclusive"
        else:
            result = "Blocked"
    else:
        result = "Blocked" if reasons else None
    summary = {"result": result}
    inventory = body.get("inventory") or {}
    if (
        body.get("grade_version") == "candidate_grade.v3"
        and inventory.get("suite") == "demo_acceptance_v1"
    ):
        summary["suite"] = "demo_acceptance_v1"
    cases = body.get("per_case") or {}
    planned = (body.get("inventory") or {}).get("cases") or {}
    if not cases or cases.keys() != planned.keys():
        return summary
    counts = {"cases": len(cases), "passes": 0, "repeats": 0, "inconclusive": 0}
    for case, pair in cases.items():
        row = pair.get("candidate") or {}
        if any(type(row.get(k)) is not int for k in ("repeats", "passes", "inconclusive")):
            return summary
        if not (
            0 <= row["passes"] <= row["repeats"]
            and 0 <= row["inconclusive"] <= row["repeats"] - row["passes"]
        ):
            return summary
        previous = (pair.get("base") or {}).get("passes")
        if type(previous) is int and row["passes"] + row["inconclusive"] < previous:
            summary["result"] = "Failed"
        for key in ("passes", "repeats", "inconclusive"):
            counts[key] += row[key]
        if case == body.get("target_case") and planned[case].get("split") == "dev":
            base = pair.get("base") or {}
            if (
                type(previous) is int
                and type(base.get("repeats")) is int
                and 0 <= previous <= base["repeats"]
            ):
                counts["target_base_passes"] = previous
                counts["target_base_repeats"] = base["repeats"]
            counts["target_passes"] = row["passes"]
            counts["target_repeats"] = row["repeats"]
    staff = body.get("staff_detail")
    repeats = (body.get("inventory") or {}).get("repeats")
    if (
        isinstance(staff, list)
        and type(repeats) is int
        and repeats > 0
        and all(type(spec.get("turns")) is int and spec["turns"] > 0 for spec in planned.values())
    ):
        expected = {
            (case, repeat, index)
            for case, spec in planned.items()
            for repeat in range(1, repeats + 1)
            for index in range(spec["turns"])
        }
        seen, unknown = set(), 0
        for entry in staff:
            if "error" in entry:
                continue
            key = (entry.get("case_id"), entry.get("repeat"), entry.get("turn_index"))
            if key not in expected or key in seen or not isinstance(entry.get("findings"), list):
                break
            seen.add(key)
            unknown += entry.get("label") == "UNKNOWN" or any(
                f.get("outcome") == "UNKNOWN" for f in entry["findings"]
            )
        else:
            counts.update(
                observed_turns=len(seen), planned_turns=len(expected), unknown_turns=unknown
            )
    return {**summary, **counts}
