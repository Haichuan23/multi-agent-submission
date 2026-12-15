from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

CURRENT_DIR = Path(__file__).resolve().parent
EXP_DIR = CURRENT_DIR.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from src.config_loader import load_config
from src.logger import ensure_dir, write_json
from src.mas_workflow import run_workflow
from src.model_factory import create_model_client

from travelplanner.dataset import SAMPLE_PATH, build_task_records, load_sample_records
from travelplanner.evaluation import evaluate_plan, parse_plan

PROMPTS_DIR = CURRENT_DIR / "prompts"


def _load_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Load cases: prefer the sampled base set; fall back to raw csv/jsonl."""
    sample_file = Path(args.sample_file)
    if sample_file.exists():
        records = load_sample_records(sample_file)
        if args.level:
            records = [r for r in records if r["level"] == args.level]
        if args.random:
            random.Random(args.seed).shuffle(records)
        records = records[args.start_index:]
        if args.limit is not None and args.limit > 0:
            records = records[: args.limit]
        return records
    return build_task_records(
        args.data,
        limit=args.limit,
        start_index=args.start_index,
        level=args.level,
    )


def _format_constraints(record: dict[str, Any]) -> str:
    constraint = record["local_constraint"]
    lines = [
        f"- Departure city (origin): {record['org']}",
        f"- Destination region: {record['dest']}",
        f"- Trip length: {record['days']} days",
        f"- Distinct destination cities to visit: {record['visiting_city_number']}",
        f"- Travel dates: {', '.join(record['date'])}",
        f"- Number of travelers: {record['people_number']}",
        f"- Total budget (USD): {record['budget']}",
    ]
    house_rule = constraint.get("house rule")
    if house_rule:
        lines.append(f"- House rule allowance required: {house_rule} (accommodations forbidding it are not allowed)")
    room_type = constraint.get("room type")
    if room_type:
        lines.append(f"- Required room type: {room_type}")
    cuisine = constraint.get("cuisine")
    if cuisine:
        lines.append(f"- Required cuisines to cover: {', '.join(cuisine)}")
    transportation = constraint.get("transportation")
    if transportation:
        lines.append(f"- Transportation restriction: {transportation}")
    if not any([house_rule, room_type, cuisine, transportation]):
        lines.append("- No special local constraints.")
    return "\n".join(lines)


def _trim_ref_info(ref_info: dict[str, Any], top_n: int) -> dict[str, Any]:
    """Cap each reference list (restaurants/attractions/accommodations/flights)
    to ``top_n`` candidates to shrink the agent context. Self-driving / taxi
    strings are kept as-is. Scoring still uses the FULL ref_info, so any name an
    agent picks from the trimmed view remains valid in the sandbox."""
    if not top_n or top_n <= 0:
        return ref_info
    return {k: (v[:top_n] if isinstance(v, list) else v) for k, v in ref_info.items()}


def _build_task_text(record: dict[str, Any], ref_top_n: int = 0) -> str:
    ref_json = json.dumps(_trim_ref_info(record["ref_info"], ref_top_n), ensure_ascii=False, indent=1)
    return (
        f"USER QUERY:\n{record['query']}\n\n"
        f"CONSTRAINT SUMMARY:\n{_format_constraints(record)}\n\n"
        "REFERENCE INFORMATION (the ONLY flights, routes, restaurants, "
        "attractions, and accommodations you may use; quote names exactly):\n"
        f"{ref_json}\n"
    )


def _case_output_paths(output_dir: Path, level: str, index: int) -> tuple[Path, Path]:
    level_dir = output_dir / level
    stem = f"tp_validation_{index}"
    return level_dir / f"{stem}_messages.jsonl", level_dir / f"{stem}_summary.json"


def _should_skip_case(summary_path: Path, resume: bool) -> bool:
    if not resume or not summary_path.exists():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return "score" in summary and "final_pass" in summary


def _print_dry_run(record: dict[str, Any]) -> None:
    constraint = record["local_constraint"]
    print(json.dumps(
        {
            "task_id": record["task_id"],
            "index": record["index"],
            "level": record["level"],
            "days": record["days"],
            "route": f"{record['org']} -> {record['dest']}",
            "visiting_city_number": record["visiting_city_number"],
            "people_number": record["people_number"],
            "budget": record["budget"],
            "dates": record["date"],
            "local_constraint": {
                "house rule": constraint.get("house rule"),
                "room type": constraint.get("room type"),
                "cuisine": constraint.get("cuisine"),
                "transportation": constraint.get("transportation"),
            },
            "ref_info_keys": list(record["ref_info"].keys()),
        },
        ensure_ascii=False,
        indent=2,
    ))


async def run_tp_case(
    record: dict[str, Any],
    args: argparse.Namespace,
    model_client: Any,
    model_key: str,
) -> dict[str, Any]:
    output_dir = ensure_dir(args.output_dir)
    message_log_path, summary_path = _case_output_paths(output_dir, record["level"], record["index"])
    ensure_dir(message_log_path.parent)

    if _should_skip_case(summary_path, args.resume):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["skipped"] = True
        summary["skip_reason"] = "completed_summary_exists"
        return summary

    base_log_fields = {
        "level": record["level"],
        "index": record["index"],
        "days": record["days"],
        "model_key": model_key,
    }

    started_at = time.perf_counter()
    result = await run_workflow(
        task_text=_build_task_text(record, getattr(args, "ref_top_n", 0)),
        prompts_dir=PROMPTS_DIR,
        topology=args.topology,
        model_client=model_client,
        message_log_path=message_log_path,
        task_id=record["task_id"],
        benchmark="TravelPlanner",
        base_log_fields=base_log_fields,
    )
    seconds = time.perf_counter() - started_at

    plan = parse_plan(result["final_answer"])
    eval_detail = evaluate_plan(plan, record)

    summary = {
        "benchmark": "TravelPlanner",
        "task_id": record["task_id"],
        "index": record["index"],
        "level": record["level"],
        "days": record["days"],
        "model_key": model_key,
        "topology": args.topology,
        "score": eval_detail["score"],
        "delivered": eval_detail["delivered"],
        "commonsense_macro_pass": eval_detail["commonsense_macro_pass"],
        "hard_macro_pass": eval_detail["hard_macro_pass"],
        "final_pass": eval_detail["final_pass"],
        "eval_detail": eval_detail,
        "num_messages": result["num_messages"],
        "llm_calls": result["num_messages"],
        "seconds": seconds,
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
        "total_tokens": result["total_tokens"],
        "message_log": str(message_log_path),
    }
    write_json(summary_path, summary)
    return summary


async def amain() -> int:
    args = build_parser().parse_args()
    records = _load_records(args)

    if args.dry_run:
        for record in records:
            _print_dry_run(record)
        return 0

    config = load_config(args.config)
    if args.model_key:
        config["run"]["model_key"] = args.model_key
    if args.max_tokens:
        config["model"]["max_tokens"] = args.max_tokens
    if args.timeout:
        config["model"]["timeout"] = args.timeout
    model_key = config["run"].get("model_key")
    model_client = create_model_client(config)

    total = len(records)
    progress = {"n": 0}
    semaphore = asyncio.Semaphore(max(1, args.concurrency))

    async def _one(record: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            try:
                summary = await run_tp_case(record, args, model_client, model_key)
            except Exception as exc:  # isolate per-case failures; --resume retries later
                summary = {"task_id": record.get("task_id"), "level": record.get("level"),
                           "index": record.get("index"), "error": repr(exc)[:300]}
            progress["n"] += 1
            print(json.dumps({
                "i": f"{progress['n']}/{total}",
                "task_id": summary.get("task_id"),
                "level": summary.get("level"),
                "score": summary.get("score"),
                "final_pass": summary.get("final_pass"),
                "delivered": summary.get("delivered"),
                "error": summary.get("error"),
            }, ensure_ascii=False), flush=True)
            return summary

    try:
        summaries = await asyncio.gather(*[_one(record) for record in records])
    finally:
        await model_client.close()

    print(json.dumps({"completed": len(summaries)}, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run TravelPlanner (sole-planning) cases with the local AutoGen MAS framework.")
    parser.add_argument("--config", default=str(EXP_DIR / "config.yaml"))
    parser.add_argument("--data", default=str(CURRENT_DIR / "data"))
    parser.add_argument("--sample_file", default=str(SAMPLE_PATH), help="Sampled base-set JSONL; used when it exists.")
    parser.add_argument("--output_dir", default=str(CURRENT_DIR / "outputs"))
    parser.add_argument("--limit", type=int, default=None, help="Max cases to run (default: all sampled).")
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--level", choices=["easy", "medium", "hard"], default=None)
    parser.add_argument("--random", action="store_true", help="Shuffle (seeded) before taking --limit, e.g. to pick one random case.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=1, help="Max cases run in parallel.")
    parser.add_argument("--max_tokens", type=int, default=None, help="Override model max_tokens for this run.")
    parser.add_argument("--timeout", type=float, default=None, help="Override per-call model timeout (seconds).")
    parser.add_argument("--ref_top_n", type=int, default=0, help="Cap reference candidates per category in agent context (0 = full).")
    parser.add_argument("--topology", default="hierarchical")
    parser.add_argument("--model_key", default="qwen")
    parser.add_argument("--resume", action="store_true", help="Skip a case when a completed summary JSON already exists.")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
