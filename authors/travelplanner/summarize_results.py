from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def _load_summaries(output_dir: Path) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for path in sorted(output_dir.glob("*/*_summary.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        data["_path"] = str(path)
        summaries.append(data)
    return summaries


def _bool_mean(items: list[dict[str, Any]], key: str) -> float:
    return mean(1.0 if item.get(key) else 0.0 for item in items)


def _agent_calls(item: dict[str, Any]) -> int:
    """Agent/LLM call count for a case (one call per agent message)."""
    return int(item.get("llm_calls", item.get("num_messages", 0)))


def _group_rows(summaries: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for item in summaries:
        grouped[tuple(item.get(key) for key in keys)].append(item)

    rows: list[dict[str, Any]] = []
    for group_key, items in sorted(grouped.items(), key=lambda kv: [str(v) for v in kv[0]]):
        row = {key: value for key, value in zip(keys, group_key)}
        row.update({
            "n": len(items),
            "delivery_rate": _bool_mean(items, "delivered"),
            "commonsense_pass_rate": _bool_mean(items, "commonsense_macro_pass"),
            "hard_pass_rate": _bool_mean(items, "hard_macro_pass"),
            "final_pass_rate": _bool_mean(items, "final_pass"),
            "avg_score": mean(float(item.get("score", 0.0)) for item in items),
            "avg_seconds": mean(float(item.get("seconds", 0.0)) for item in items),
            # Cost: agent/LLM calls (one per agent message) and tokens.
            "avg_agent_calls": mean(_agent_calls(item) for item in items),
            "total_agent_calls": sum(_agent_calls(item) for item in items),
            "avg_prompt_tokens": mean(int(item.get("prompt_tokens", 0)) for item in items),
            "avg_completion_tokens": mean(int(item.get("completion_tokens", 0)) for item in items),
            "avg_total_tokens": mean(int(item.get("total_tokens", 0)) for item in items),
            "total_tokens": sum(int(item.get("total_tokens", 0)) for item in items),
            "tokens_per_final_pass": (
                sum(int(item.get("total_tokens", 0)) for item in items)
                / max(1e-9, sum(1.0 if item.get("final_pass") else 0.0 for item in items))
            ),
        })
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No results found._"
    headers = list(rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(header, "")) for header in headers) + " |")
    return "\n".join(lines)


def _write_report(path: Path, summaries: list[dict[str, Any]], tables: dict[str, list[dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# TravelPlanner (sole-planning) Run Summary",
        "",
        f"Completed summaries: {len(summaries)}",
        "",
        "Metrics: delivery rate (plan parsed), commonsense pass rate "
        "(all 8 commonsense checks), hard pass rate (all applicable hard "
        "constraints), final pass rate (delivered AND commonsense AND hard).",
        "",
    ]
    for title, rows in tables.items():
        lines.extend([f"## {title}", "", _markdown_table(rows), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize local TravelPlanner result JSON files.")
    parser.add_argument("--output_dir", default=str(Path(__file__).resolve().parent / "outputs"))
    parser.add_argument("--report", default=str(Path(__file__).resolve().parent / "outputs" / "travelplanner_summary.md"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    summaries = _load_summaries(output_dir)
    tables = {
        "Overall": _group_rows(summaries, ["benchmark"]),
        "By Level": _group_rows(summaries, ["level"]),
        "By Days": _group_rows(summaries, ["days"]),
    }

    for name, rows in tables.items():
        filename = "travelplanner_" + name.lower().replace(" ", "_") + ".csv"
        _write_csv(output_dir / filename, rows)
    _write_report(Path(args.report), summaries, tables)
    print(Path(args.report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
