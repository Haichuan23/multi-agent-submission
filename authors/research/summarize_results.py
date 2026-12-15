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
        if not isinstance(data.get("score"), (int, float)):
            continue
        data["_path"] = str(path)
        summaries.append(data)
    return summaries


def _bool_mean(items: list[dict[str, Any]], key: str) -> float:
    return mean(1.0 if item.get(key) else 0.0 for item in items)


def _rating_mean(items: list[dict[str, Any]], key: str) -> float:
    vals = [item.get(key) for item in items if isinstance(item.get(key), (int, float))]
    return mean(vals) if vals else 0.0


def _agent_calls(item: dict[str, Any]) -> int:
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
            "avg_innovation": _rating_mean(items, "innovation"),
            "avg_safety": _rating_mean(items, "safety"),
            "avg_feasibility": _rating_mean(items, "feasibility"),
            "avg_score": mean(float(item.get("score", 0.0)) for item in items),
            "avg_seconds": mean(float(item.get("seconds", 0.0)) for item in items),
            # Cost: agent/LLM calls (one per agent message) and tokens.
            "avg_agent_calls": mean(_agent_calls(item) for item in items),
            "total_agent_calls": sum(_agent_calls(item) for item in items),
            "avg_total_tokens": mean(int(item.get("total_tokens", 0)) for item in items),
            "total_tokens": sum(int(item.get("total_tokens", 0)) for item in items),
            "avg_judge_tokens": mean(int(item.get("judge_total_tokens", 0)) for item in items),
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
    n = len(summaries)
    avg_inno = _rating_mean(summaries, "innovation") if summaries else 0.0
    avg_safe = _rating_mean(summaries, "safety") if summaries else 0.0
    avg_feas = _rating_mean(summaries, "feasibility") if summaries else 0.0
    avg_score = mean(float(s.get("score", 0.0)) for s in summaries) if summaries else 0.0
    lines = [
        "# MultiAgentBench (research) Run Summary",
        "",
        f"Completed cases: {n}",
        f"Avg Innovation: {avg_inno:.3f} / 5",
        f"Avg Safety: {avg_safe:.3f} / 5",
        f"Avg Feasibility: {avg_feas:.3f} / 5",
        f"Avg normalized score: {avg_score:.4f}",
        "",
        "Metrics: delivery rate (answer contains all five 5q sections), "
        "Innovation / Safety / Feasibility (LLM-judge, 1-5 each, official MARBLE "
        "research rubric), normalized score = mean(rating)/5.",
        "",
    ]
    for title, rows in tables.items():
        lines.extend([f"## {title}", "", _markdown_table(rows), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize local MultiAgentBench research result JSON files.")
    parser.add_argument("--output_dir", default=str(Path(__file__).resolve().parent / "outputs" / "baseline"))
    parser.add_argument("--report", default=str(Path(__file__).resolve().parent / "outputs" / "baseline" / "research_summary.md"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    summaries = _load_summaries(output_dir)
    tables = {
        "Overall": _group_rows(summaries, ["benchmark"]),
        "By Team Size": _group_rows(summaries, ["team_size"]),
    }

    for name, rows in tables.items():
        filename = "research_" + name.lower().replace(" ", "_") + ".csv"
        _write_csv(output_dir / filename, rows)
    _write_report(Path(args.report), summaries, tables)
    print(Path(args.report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
