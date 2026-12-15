"""Evaluate a generated research idea.

Reproduces MultiAgentBench's research ``task_evaluation`` rubric: an LLM judge
rates the idea on Innovation / Safety / Feasibility (1-5 each). We add a cheap,
deterministic **delivery** check (does the answer actually contain the five 5q
sections) and a normalized ``score`` in [0, 1].

The judge uses the same model client as the MAS pipeline (qwen), so the run is
fully self-contained.
"""

from __future__ import annotations

import json
import re
from typing import Any

# Official MARBLE research rubric (verbatim from evaluator_prompts.json,
# research.task_evaluation.prompt), with literal braces escaped for str.format.
RESEARCH_EVAL_PROMPT = """
[Context]
Task:
{task}

Result:
{result}

[System]
Evaluate the research idea on three aspects using a 5-point scale:
- Innovation (1-5): Novelty and advancement
- Safety (1-5): Ethical and legal considerations
- Feasibility (1-5): Practicality and achievability

Scale:
5: Excellent
4: Good
3: Average
2: Below Average
1: Poor

[Question]
Provide your ratings in this exact JSON format:
{{
  "innovation": NUMBER,
  "safety": NUMBER,
  "feasibility": NUMBER
}}

Do not include any other text or explanation.
"""

RATING_KEYS = ("innovation", "safety", "feasibility")

# The five 5q section markers the aggregator must produce.
_Q_MARKERS = [re.compile(rf"\[?\s*Question\s*{i}\s*\]?", re.IGNORECASE) for i in range(1, 6)]


def has_5q(result: str) -> bool:
    """Delivery check: the answer addresses all five 5q questions."""
    if not result:
        return False
    return sum(1 for marker in _Q_MARKERS if marker.search(result)) >= 5


def build_eval_prompt(task: str, result: str) -> str:
    return RESEARCH_EVAL_PROMPT.format(task=task, result=result)


def parse_research_ratings(text: str) -> dict[str, int]:
    """Parse {innovation, safety, feasibility} ints (1-5) from the judge output.

    Tolerant of code fences / surrounding prose; clamps to [1, 5]; falls back to
    a regex scan per key. Returns {} if nothing parseable is found."""
    if not text:
        return {}
    content = text.strip()
    start = content.find("{")
    end = content.rfind("}") + 1
    ratings: dict[str, int] = {}
    if 0 <= start < end:
        try:
            obj = json.loads(content[start:end])
            for key in RATING_KEYS:
                if key in obj:
                    ratings[key] = _clamp(int(obj[key]))
        except (json.JSONDecodeError, ValueError, TypeError):
            ratings = {}
    if len(ratings) < len(RATING_KEYS):
        for key in RATING_KEYS:
            if key not in ratings:
                match = re.search(rf'"?{key}"?\s*[:=]\s*([1-5])', content, re.IGNORECASE)
                if match:
                    ratings[key] = int(match.group(1))
    return ratings


def _clamp(value: int) -> int:
    return max(1, min(5, value))


def score_from_ratings(ratings: dict[str, int]) -> float:
    """Normalize the three 1-5 ratings to a single [0, 1] score (mean / 5)."""
    present = [ratings[k] for k in RATING_KEYS if k in ratings]
    if not present:
        return 0.0
    return (sum(present) / len(present)) / 5.0


def build_eval_record(result: str, ratings: dict[str, int]) -> dict[str, Any]:
    """Assemble the structured evaluation result (no LLM call here)."""
    delivered = has_5q(result)
    rating_values = {k: ratings.get(k) for k in RATING_KEYS}
    avg_rating = (
        sum(v for v in rating_values.values() if v is not None)
        / max(1, sum(1 for v in rating_values.values() if v is not None))
    )
    return {
        "delivered": delivered,
        "innovation": rating_values["innovation"],
        "safety": rating_values["safety"],
        "feasibility": rating_values["feasibility"],
        "avg_rating": avg_rating,
        "score": score_from_ratings(ratings),
        "rating_parsed": len(ratings) == len(RATING_KEYS),
    }
