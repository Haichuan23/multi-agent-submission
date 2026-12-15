"""Self-contained correctness tests for the TravelPlanner scorer.

No LLM / no network. Builds a synthetic *valid* plan from a real sampled case
(using only names present in that case's structured ref-info), asserts the
scorer accepts it, then mutates it to confirm the relevant checks flip to fail.

Run:
    python -m pytest travelplanner/tests/test_evaluation.py
or simply:
    python travelplanner/tests/test_evaluation.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[2]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from travelplanner import reference as ref_lookup
from travelplanner.dataset import load_sample_records
from travelplanner.evaluation import (
    evaluate_plan,
    is_valid_attractions,
    is_valid_information_in_sandbox,
    is_valid_restaurants,
    parse_plan,
)


def _pick_case() -> dict:
    """First sampled 3-day, single-city case with enough real options to build a
    fully valid plan (6+ restaurants, 4+ attractions, round-trip flights)."""
    for rec in load_sample_records():
        if rec["days"] != 3 or rec["visiting_city_number"] != 1:
            continue
        ref, org, dest = rec["ref_info"], rec["org"], rec["dest"]
        rests = [n for n in ref_lookup.restaurants(ref, dest) if "," not in n]
        attrs = [n for n in ref_lookup.attractions(ref, dest) if "," not in n]
        accs = [n for n in ref_lookup.accommodations(ref, dest) if "," not in n]
        out_f = list(ref_lookup.flights(ref, org, dest))
        back_f = list(ref_lookup.flights(ref, dest, org))
        if len(rests) >= 6 and len(attrs) >= 4 and accs and out_f and back_f:
            return rec
    raise AssertionError("No suitable sampled case found to build a valid plan.")


def _build_valid_plan(rec: dict) -> list[dict]:
    ref, org, dest = rec["ref_info"], rec["org"], rec["dest"]
    r = [n for n in ref_lookup.restaurants(ref, dest) if "," not in n][:6]
    a = [n for n in ref_lookup.attractions(ref, dest) if "," not in n][:4]
    acc = next(n for n in ref_lookup.accommodations(ref, dest) if "," not in n)
    out_f = next(iter(ref_lookup.flights(ref, org, dest)))
    back_f = next(iter(ref_lookup.flights(ref, dest, org)))
    return [
        {
            "day": 1,
            "current_city": f"from {org} to {dest}",
            "transportation": f"Flight Number: {out_f}, from {org} to {dest}",
            "breakfast": "-",
            "lunch": f"{r[0]}, {dest}",
            "dinner": f"{r[1]}, {dest}",
            "attraction": f"{a[0]}, {dest}; {a[1]}, {dest}",
            "accommodation": f"{acc}, {dest}",
        },
        {
            "day": 2,
            "current_city": dest,
            "transportation": "-",
            "breakfast": f"{r[2]}, {dest}",
            "lunch": f"{r[3]}, {dest}",
            "dinner": f"{r[4]}, {dest}",
            "attraction": f"{a[2]}, {dest}; {a[3]}, {dest}",
            "accommodation": f"{acc}, {dest}",
        },
        {
            "day": 3,
            "current_city": f"from {dest} to {org}",
            "transportation": f"Flight Number: {back_f}, from {dest} to {org}",
            "breakfast": f"{r[5]}, {dest}",
            "lunch": "-",
            "dinner": "-",
            "attraction": "-",
            "accommodation": "-",
        },
    ]


def test_parse_plan_handles_fenced_and_bare() -> None:
    bare = '{"plan": [{"day": 1, "current_city": "X"}]}'
    fenced = "Here is the plan:\n```json\n" + bare + "\n```\nThanks!"
    assert len(parse_plan(bare)) == 1
    assert len(parse_plan(fenced)) == 1
    assert parse_plan("not a plan at all") == []
    print("PASS test_parse_plan_handles_fenced_and_bare")


def test_synthetic_valid_plan_passes() -> None:
    rec = _pick_case()
    plan = _build_valid_plan(rec)
    result = evaluate_plan(plan, rec)
    assert result["delivered"] is True
    assert is_valid_restaurants(plan, rec) is True
    assert is_valid_attractions(plan, rec) is True
    assert is_valid_information_in_sandbox(plan, rec) is True
    assert result["commonsense"]["is_reasonable_visiting_city"] is True
    assert result["commonsense"]["is_not_absent"] is True
    print(f"PASS test_synthetic_valid_plan_passes (case {rec['task_id']}, "
          f"commonsense_macro={result['commonsense_macro_pass']})")


def test_mutations_fail_the_right_check() -> None:
    rec = _pick_case()
    plan = _build_valid_plan(rec)
    assert is_valid_restaurants(plan, rec) is True

    # Duplicate a restaurant across days -> no-repeat check must fail.
    dup = copy.deepcopy(plan)
    dup[1]["breakfast"] = dup[0]["lunch"]
    assert is_valid_restaurants(dup, rec) is False

    # Inject a non-existent attraction -> sandbox-validity must fail.
    fake = copy.deepcopy(plan)
    fake[0]["attraction"] = f"Totally Fake Attraction XYZ, {rec['dest']}"
    assert is_valid_information_in_sandbox(fake, rec) is False
    print("PASS test_mutations_fail_the_right_check")


def test_alignment_and_sample_size() -> None:
    records = load_sample_records()
    assert len(records) == 100, f"expected 100 sampled cases, got {len(records)}"
    for rec in records[:10]:
        keys = list(rec["ref_info"].keys())
        joined = " | ".join(keys)
        # org is always the literal departure city in flight/driving keys.
        # (dest may be a region/state for multi-city trips, so we don't require it.)
        assert rec["org"] in joined, f"ref-info missing origin for {rec['task_id']}"
        assert any(k.lower().startswith("attractions in ") for k in keys), (
            f"ref-info missing attractions for {rec['task_id']}"
        )
    print("PASS test_alignment_and_sample_size (100 cases, ref aligned)")


def _run_all() -> int:
    test_parse_plan_handles_fenced_and_bare()
    test_alignment_and_sample_size()
    test_synthetic_valid_plan_passes()
    test_mutations_fail_the_right_check()
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
