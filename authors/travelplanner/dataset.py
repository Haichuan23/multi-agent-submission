"""TravelPlanner (sole-planning) dataset loader for the MAS experiment framework.

Reads the local ``validation.csv`` (180 rows) and the aligned structured
``validation_ref_info.jsonl`` (180 lines, line ``i`` aligns with csv row ``i``)
and turns each row into a flat task record consumable by ``run_travelplanner``.

We only ever use the *structured* ``validation_ref_info.jsonl`` for reference
lookups / scoring; the csv ``reference_information`` column (a stringified
pandas table) is intentionally ignored because it is brittle to parse.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = CURRENT_DIR / "data"
# Sampled experiment base set (written by build_experiment_data.py).
SAMPLE_PATH = DEFAULT_DATA_DIR / "tp_sample100.jsonl"


def load_sample_records(path: str | Path = SAMPLE_PATH) -> list[dict[str, Any]]:
    """Load the sampled experiment base set (self-contained record per line)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"TravelPlanner sample file not found: {path}. Run build_experiment_data.py first.")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_validation(data_dir: str | Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load ``validation.csv`` as a pandas DataFrame (180 rows)."""
    path = Path(data_dir) / "validation.csv"
    if not path.exists():
        raise FileNotFoundError(f"TravelPlanner validation.csv not found: {path}")
    return pd.read_csv(path)


def load_ref_info(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[dict[str, Any]]:
    """Load ``validation_ref_info.jsonl`` -> list[dict], one per line."""
    path = Path(data_dir) / "validation_ref_info.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"TravelPlanner ref-info jsonl not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _literal(value: Any, default: Any) -> Any:
    """Best-effort ``ast.literal_eval`` that falls back to ``default``."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return default


def parse_local_constraint(raw: Any) -> dict[str, Any]:
    """Parse the ``local_constraint`` dict-string and normalize the nested
    ``cuisine`` list-string into a real ``list[str]`` (or ``None``)."""
    constraint = _literal(raw, {})
    if not isinstance(constraint, dict):
        constraint = {}
    result: dict[str, Any] = {
        "house rule": constraint.get("house rule"),
        "cuisine": constraint.get("cuisine"),
        "room type": constraint.get("room type"),
        "transportation": constraint.get("transportation"),
    }
    cuisine = result["cuisine"]
    if isinstance(cuisine, str):
        cuisine = _literal(cuisine, None)
    if isinstance(cuisine, (list, tuple)):
        cuisine = [str(item) for item in cuisine]
    elif cuisine is not None and not isinstance(cuisine, list):
        cuisine = [str(cuisine)]
    result["cuisine"] = cuisine
    return result


def build_task_records(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    limit: int | None = None,
    start_index: int = 0,
    level: str | None = None,
) -> list[dict[str, Any]]:
    """Build flat task records aligned with the structured ref-info.

    Each record::

        {"task_id", "benchmark", "index", "query", "org", "dest", "days",
         "visiting_city_number", "date":[...], "people_number", "budget",
         "level", "local_constraint": <parsed dict>, "ref_info": <aligned dict>}
    """
    df = load_validation(data_dir)
    ref_info = load_ref_info(data_dir)
    if len(df) != len(ref_info):
        raise ValueError(
            f"csv/jsonl length mismatch: {len(df)} != {len(ref_info)}"
        )

    records: list[dict[str, Any]] = []
    for i, row in df.iterrows():
        index = int(i)
        if index < start_index:
            continue
        row_level = str(row["level"]).strip()
        if level is not None and row_level != level:
            continue
        dates = _literal(row["date"], [])
        if not isinstance(dates, list):
            dates = list(dates) if dates else []
        records.append(
            {
                "task_id": f"tp_validation_{index}",
                "benchmark": "TravelPlanner",
                "index": index,
                "query": str(row["query"]),
                "org": str(row["org"]),
                "dest": str(row["dest"]),
                "days": int(row["days"]),
                "visiting_city_number": int(row["visiting_city_number"]),
                "date": [str(d) for d in dates],
                "people_number": int(row["people_number"]),
                "budget": int(row["budget"]),
                "level": row_level,
                "local_constraint": parse_local_constraint(row["local_constraint"]),
                "ref_info": ref_info[index],
            }
        )
        if limit is not None and len(records) >= limit:
            break
    return records


def main() -> int:
    df = load_validation()
    ref_info = load_ref_info()
    assert len(df) == len(ref_info) == 180, (
        f"expected 180==180==180, got csv={len(df)} jsonl={len(ref_info)}"
    )

    records = build_task_records()
    by_level = Counter(rec["level"] for rec in records)
    by_days = Counter(rec["days"] for rec in records)
    by_cities = Counter(rec["visiting_city_number"] for rec in records)

    print(f"Total cases: {len(records)}")
    print("By level:", dict(sorted(by_level.items())))
    print("By days:", dict(sorted(by_days.items())))
    print("By visiting_city_number:", dict(sorted(by_cities.items())))

    # Spot-check alignment of the first case (org/dest appear in ref-info keys).
    rec0 = records[0]
    keys0 = " | ".join(rec0["ref_info"].keys())
    assert rec0["org"] in keys0 and rec0["dest"] in keys0, (
        "ref-info alignment check failed for case 0"
    )
    print(
        f"Case 0 alignment OK: {rec0['org']} -> {rec0['dest']} "
        f"({rec0['days']} days, level={rec0['level']})"
    )
    print("Assertion 180==180==180 PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
