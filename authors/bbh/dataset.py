from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
# Sampled experiment base set (written by build_experiment_data.py).
# Final test set = 150 items (the original 100 + 50 disjoint extras, seed 42).
SAMPLE_PATH = DEFAULT_DATA_DIR / "bbh_sample150.jsonl"

# The 27 BIG-Bench Hard (BBH) tasks shipped as local parquet files.
BBH_TASKS: list[str] = [
    "boolean_expressions",
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "dyck_languages",
    "formal_fallacies",
    "geometric_shapes",
    "hyperbaton",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "logical_deduction_three_objects",
    "movie_recommendation",
    "multistep_arithmetic_two",
    "navigate",
    "object_counting",
    "penguins_in_a_table",
    "reasoning_about_colored_objects",
    "ruin_names",
    "salient_translation_error_detection",
    "snarks",
    "sports_understanding",
    "temporal_sequences",
    "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects",
    "tracking_shuffled_objects_three_objects",
    "web_of_lies",
    "word_sorting",
]

# Short, neutral hint per task to give MAS agents minimal framing without
# leaking answers. Used as the ``context`` field of each record.
_TASK_HINTS: dict[str, str] = {
    "boolean_expressions": "Evaluate the boolean expression to True or False.",
    "causal_judgement": "Answer the causal-attribution question with Yes or No.",
    "date_understanding": "Reason about dates and pick the correct option.",
    "disambiguation_qa": "Resolve the pronoun's antecedent and pick the option.",
    "dyck_languages": "Predict the sequence of closing brackets that balances the input.",
    "formal_fallacies": "Decide whether the argument is deductively valid or invalid.",
    "geometric_shapes": "Identify the shape drawn by the SVG path and pick the option.",
    "hyperbaton": "Choose the sentence with the correct adjective order.",
    "logical_deduction_five_objects": "Deduce the ordering from the constraints and pick the option.",
    "logical_deduction_seven_objects": "Deduce the ordering from the constraints and pick the option.",
    "logical_deduction_three_objects": "Deduce the ordering from the constraints and pick the option.",
    "movie_recommendation": "Pick the most similar movie option.",
    "multistep_arithmetic_two": "Compute the value of the arithmetic expression.",
    "navigate": "Determine whether the agent returns to the start (Yes/No).",
    "object_counting": "Count the requested objects and give the number.",
    "penguins_in_a_table": "Reason over the table and pick the correct option.",
    "reasoning_about_colored_objects": "Reason about object colors and pick the option.",
    "ruin_names": "Pick the option that humorously edits the given name.",
    "salient_translation_error_detection": "Identify the error type in the translation and pick the option.",
    "snarks": "Pick which sentence is sarcastic.",
    "sports_understanding": "Decide whether the sentence is plausible (yes/no).",
    "temporal_sequences": "Find the time window in which the event could have happened.",
    "tracking_shuffled_objects_five_objects": "Track the swaps and pick the final assignment.",
    "tracking_shuffled_objects_seven_objects": "Track the swaps and pick the final assignment.",
    "tracking_shuffled_objects_three_objects": "Track the swaps and pick the final assignment.",
    "web_of_lies": "Track who tells the truth and answer Yes or No.",
    "word_sorting": "Sort the given words alphabetically.",
}


def load_task_frame(task: str, data_dir: str | Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load the parquet frame for a single BBH task (columns: input, target)."""
    if task not in BBH_TASKS:
        raise ValueError(f"Unknown BBH task: {task}")
    path = Path(data_dir) / f"{task}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"BBH parquet not found: {path}")
    return pd.read_parquet(path)


def build_task_records(
    task: str,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    limit: int | None = None,
    start_index: int = 0,
) -> list[dict[str, Any]]:
    """Build a list of task records for one BBH task.

    Each record is a dict with ``task_id``, ``benchmark``, ``task``, ``index``,
    ``question`` (the raw ``input``), ``target``, and a short ``context`` hint.
    """
    frame = load_task_frame(task, data_dir)
    hint = _TASK_HINTS.get(task, "Solve the reasoning problem and give the final answer.")
    records: list[dict[str, Any]] = []
    end = len(frame) if limit is None else min(len(frame), start_index + limit)
    for i in range(start_index, end):
        row = frame.iloc[i]
        records.append(
            {
                "task_id": f"bbh_{task}_{i}",
                "benchmark": "BBH",
                "task": task,
                "index": i,
                "question": str(row["input"]),
                "target": str(row["target"]),
                "context": [f"BBH task: {task}.", hint],
            }
        )
    return records


def load_sample_records(path: str | Path = SAMPLE_PATH) -> list[dict[str, Any]]:
    """Load the sampled experiment base set (one flat record per line)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"BBH sample file not found: {path}. Run build_experiment_data.py first.")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Print per-task BBH counts (sanity check).")
    parser.add_argument("--data", default=str(DEFAULT_DATA_DIR))
    args = parser.parse_args()

    data_dir = Path(args.data)
    raw_present = any((data_dir / f"{task}.parquet").exists() for task in BBH_TASKS)
    if raw_present:
        total = 0
        for task in BBH_TASKS:
            frame = load_task_frame(task, data_dir)
            total += len(frame)
            print(f"{task:45s} {len(frame):5d}")
        print(f"{'TOTAL':45s} {total:5d} across {len(BBH_TASKS)} tasks")
    if SAMPLE_PATH.exists():
        from collections import Counter

        sample = load_sample_records()
        print(f"\nSample base set: {len(sample)} items ({SAMPLE_PATH.name})")
        print("task coverage:", dict(sorted(Counter(r["task"] for r in sample).items())))
    elif not raw_present:
        print("No raw parquet and no sample file found. Run build_experiment_data.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
