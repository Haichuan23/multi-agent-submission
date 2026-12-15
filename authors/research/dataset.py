"""Load the MultiAgentBench (MARBLE) *research* scenario.

Each of the 100 tasks asks a team of expert "co-author" agents to collaboratively
produce a new research idea, in the standardized **5q** format (5 core questions),
based on a paper Introduction. We adapt it to this project's fixed MAS pipeline
(Planner -> Researcher_1 + Researcher_2 -> Critic -> Aggregator), feeding the
paper's expert profiles in as perspectives, and score the final 5q idea with the
official research rubric (innovation / safety / feasibility) via an LLM judge.

Source: MultiagentBench/MARBLE ``multiagentbench/research/research_main.jsonl``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
# The research scenario ships exactly 100 tasks; the whole file is the base set.
SAMPLE_PATH = DEFAULT_DATA_DIR / "research_main.jsonl"


def _agent_count_bucket(n: int) -> str:
    """A coarse size bucket by number of collaborating experts. NOTE: this is a
    team-size proxy, not the official easy/medium/hard label (that ResearchTown
    label is not shipped in research_main.jsonl)."""
    if n <= 2:
        return "small"
    if n <= 5:
        return "medium"
    return "large"


def build_task_records(
    data_path: str | Path = SAMPLE_PATH,
    limit: int | None = None,
    start_index: int = 0,
) -> list[dict[str, Any]]:
    """Build flat task records from the research JSONL.

    Each record: ``task_id``, ``benchmark``, ``index``, ``raw_task_id``,
    ``introduction`` (the full task prompt incl. the embedded 5q instruction),
    ``output_format``, ``profiles`` (list of expert profile strings),
    ``num_agents``, ``team_size`` bucket, and ``metrics`` flags.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Research data not found: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    end = len(rows) if limit is None else min(len(rows), start_index + limit)
    records: list[dict[str, Any]] = []
    for i in range(start_index, end):
        row = rows[i]
        profiles = [a.get("profile", "") for a in row.get("agents", [])]
        num_agents = len(profiles)
        task = row.get("task", {})
        records.append(
            {
                "task_id": f"research_{row['task_id']}",
                "benchmark": "MultiAgentBench-Research",
                "index": i,
                "raw_task_id": row["task_id"],
                "introduction": task.get("content", ""),
                "output_format": task.get("output_format", ""),
                "profiles": profiles,
                "num_agents": num_agents,
                "team_size": _agent_count_bucket(num_agents),
                "metrics": row.get("metrics", {}),
            }
        )
    return records


def load_sample_records(path: str | Path = SAMPLE_PATH) -> list[dict[str, Any]]:
    """Load all research task records (alias of build_task_records over the base set)."""
    return build_task_records(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sanity-check the research base set.")
    parser.add_argument("--data", default=str(SAMPLE_PATH))
    args = parser.parse_args()

    records = build_task_records(args.data)
    from collections import Counter

    print(f"records: {len(records)}")
    print("team_size:", dict(sorted(Counter(r["team_size"] for r in records).items())))
    print("num_agents:", dict(sorted(Counter(r["num_agents"] for r in records).items())))
    sample = records[0]
    print("\nexample task_id:", sample["task_id"], "num_agents:", sample["num_agents"])
    print("introduction head:", sample["introduction"][:160].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
