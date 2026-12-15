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
        if path.parent.name == "batch_logs":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        data["_path"] = str(path)
        data.update(_message_metrics(data))
        summaries.append(data)
    return summaries


def _message_metrics(summary: dict[str, Any]) -> dict[str, int]:
    message_log = Path(str(summary.get("message_log", "")))
    metrics = {
        "message_events": 0,
        "neighbor_messages": 0,
        "final_answers": 0,
        "estimated_llm_calls": 0,
    }
    if not message_log.exists():
        return metrics

    llm_call_keys: set[tuple[Any, ...]] = set()
    with message_log.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            metrics["message_events"] += 1
            message_type = event.get("message_type")
            if message_type == "neighbor_message":
                metrics["neighbor_messages"] += 1
            elif message_type == "final_answer":
                metrics["final_answers"] += 1
            llm_call_keys.add((
                event.get("round"),
                event.get("sender"),
                message_type,
                event.get("raw_content"),
            ))
    metrics["estimated_llm_calls"] = len(llm_call_keys)
    return metrics


def _group_rows(summaries: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for item in summaries:
        grouped[tuple(item.get(key) for key in keys)].append(item)

    rows: list[dict[str, Any]] = []
    for group_key, items in sorted(grouped.items()):
        row = {key: value for key, value in zip(keys, group_key)}
        row.update({
            "n": len(items),
            "avg_score": mean(float(item.get("score", 0.0)) for item in items),
            "full_score_rate": mean(1.0 if float(item.get("score", 0.0)) >= 1.0 else 0.0 for item in items),
            "avg_seconds": mean(float(item.get("seconds", 0.0)) for item in items),
            "avg_prompt_tokens": mean(int(item.get("prompt_tokens", 0)) for item in items),
            "avg_completion_tokens": mean(int(item.get("completion_tokens", 0)) for item in items),
            "avg_total_tokens": mean(int(item.get("total_tokens", 0)) for item in items),
            "total_tokens": sum(int(item.get("total_tokens", 0)) for item in items),
            "avg_neighbor_messages": mean(int(item.get("neighbor_messages", 0)) for item in items),
            "avg_final_answers": mean(int(item.get("final_answers", 0)) for item in items),
            "avg_message_events": mean(int(item.get("message_events", 0)) for item in items),
            "avg_estimated_llm_calls": mean(int(item.get("estimated_llm_calls", 0)) for item in items),
            "total_neighbor_messages": sum(int(item.get("neighbor_messages", 0)) for item in items),
            "total_estimated_llm_calls": sum(int(item.get("estimated_llm_calls", 0)) for item in items),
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
        "# AgentsNet Full Run Summary",
        "",
        f"Completed summaries: {len(summaries)} / 135",
        "",
    ]
    for title, rows in tables.items():
        lines.extend([f"## {title}", "", _markdown_table(rows), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _compact_task_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact_rows: list[dict[str, Any]] = []
    for row in rows:
        compact_rows.append({
            "task": row["task"],
            "n": row["n"],
            "avg_score": row["avg_score"],
            "full_score_rate": row["full_score_rate"],
            "avg_total_tokens": row["avg_total_tokens"],
            "total_tokens": row["total_tokens"],
            "avg_prompt_tokens": row["avg_prompt_tokens"],
            "avg_completion_tokens": row["avg_completion_tokens"],
            "avg_neighbor_messages": row["avg_neighbor_messages"],
            "avg_estimated_llm_calls": row["avg_estimated_llm_calls"],
        })
    return compact_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize local AgentsNet result JSON files.")
    parser.add_argument("--output_dir", default=str(Path(__file__).resolve().parent / "outputs"))
    parser.add_argument("--report", default=str(Path(__file__).resolve().parent / "outputs" / "agentsnet_summary.md"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    summaries = _load_summaries(output_dir)
    tables = {
        "Overall By Task": _group_rows(summaries, ["task"]),
        "By Task And Graph Size": _group_rows(summaries, ["task", "num_nodes"]),
        "By Task And Graph Generator": _group_rows(summaries, ["task", "graph_generator"]),
    }

    for name, rows in tables.items():
        filename = name.lower().replace(" ", "_") + ".csv"
        _write_csv(output_dir / filename, rows)
    _write_csv(output_dir / "score_token_by_task.csv", _compact_task_rows(tables["Overall By Task"]))
    _write_report(Path(args.report), summaries, tables)
    print(Path(args.report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
