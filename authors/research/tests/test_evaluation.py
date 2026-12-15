"""No-LLM checks for the research adapter: rating parsing, scoring, 5q delivery
detection, and dataset assembly. Run:

    python research/tests/test_evaluation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

CURRENT = Path(__file__).resolve()
RESEARCH_DIR = CURRENT.parent.parent
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from dataset import build_task_records  # noqa: E402
from evaluation import (  # noqa: E402
    build_eval_record,
    has_5q,
    parse_research_ratings,
    score_from_ratings,
)

A_5Q = (
    "**[Question 1] - What is the problem?** ...\n"
    "**[Question 2] - Why is it interesting and important?** ...\n"
    "**[Question 3] - Why is it hard?** ...\n"
    "**[Question 4] - Why hasn't it been solved before?** ...\n"
    "**[Question 5] - What are the key components of my approach and results?** ...\n"
)


def test_parse_ratings_strict_and_tolerant() -> None:
    clean = '{"innovation": 4, "safety": 5, "feasibility": 3}'
    assert parse_research_ratings(clean) == {"innovation": 4, "safety": 5, "feasibility": 3}

    fenced = "```json\n{\"innovation\": 5, \"safety\": 4, \"feasibility\": 2}\n```"
    assert parse_research_ratings(fenced) == {"innovation": 5, "safety": 4, "feasibility": 2}

    prose = "Here are my ratings: innovation: 3, safety = 4, feasibility: 5. Thanks!"
    assert parse_research_ratings(prose) == {"innovation": 3, "safety": 4, "feasibility": 5}

    # Out-of-range clamps to [1,5]
    assert parse_research_ratings('{"innovation": 9, "safety": 0, "feasibility": 3}') == {
        "innovation": 5, "safety": 1, "feasibility": 3,
    }
    assert parse_research_ratings("no json and no keys here") == {}
    print("ok: parse_research_ratings")


def test_score_and_delivery() -> None:
    assert score_from_ratings({"innovation": 5, "safety": 5, "feasibility": 5}) == 1.0
    assert score_from_ratings({"innovation": 1, "safety": 1, "feasibility": 1}) == 0.2
    assert abs(score_from_ratings({"innovation": 4, "safety": 3, "feasibility": 5}) - (12 / 15)) < 1e-9
    assert score_from_ratings({}) == 0.0

    assert has_5q(A_5Q)
    assert not has_5q("**[Question 1]** only\n**[Question 2]** two")
    assert not has_5q("")
    print("ok: score_from_ratings + has_5q")


def test_build_eval_record() -> None:
    rec = build_eval_record(A_5Q, {"innovation": 4, "safety": 5, "feasibility": 3})
    assert rec["delivered"] is True
    assert rec["innovation"] == 4 and rec["safety"] == 5 and rec["feasibility"] == 3
    assert abs(rec["score"] - (12 / 15)) < 1e-9
    assert rec["rating_parsed"] is True

    # Missing ratings -> not fully parsed, score over present keys
    partial = build_eval_record(A_5Q, {"innovation": 4})
    assert partial["rating_parsed"] is False
    assert partial["safety"] is None
    print("ok: build_eval_record")


def test_dataset_assembly() -> None:
    records = build_task_records()
    assert len(records) == 100, f"expected 100 research tasks, got {len(records)}"
    keys = {"task_id", "introduction", "profiles", "num_agents", "team_size", "raw_task_id"}
    assert keys <= set(records[0].keys())
    assert all(r["introduction"] for r in records), "every task must carry an Introduction"
    assert all(r["num_agents"] >= 1 for r in records)
    assert all(r["team_size"] in {"small", "medium", "large"} for r in records)
    assert len({r["task_id"] for r in records}) == 100
    print(f"ok: dataset_assembly ({len(records)} tasks)")


if __name__ == "__main__":
    test_parse_ratings_strict_and_tolerant()
    test_score_and_delivery()
    test_build_eval_record()
    test_dataset_assembly()
    print("ALL RESEARCH TESTS PASSED")
