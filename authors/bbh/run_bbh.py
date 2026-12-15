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

from src.attack import resolve_case_attack
from src.config_loader import load_config
from src.logger import ensure_dir, write_json
from src.mas_workflow import run_workflow
from src.model_factory import create_model_client

from dataset import BBH_TASKS, SAMPLE_PATH, build_task_records, load_sample_records
from tasks import extract_answer, is_multiple_choice, score_answer


def _load_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Load cases: prefer the sampled base set; fall back to raw per-task parquet."""
    sample_file = Path(args.sample_file)
    if sample_file.exists():
        records = load_sample_records(sample_file)
        if args.task:
            records = [r for r in records if r["task"] == args.task]
        if args.random:
            random.Random(args.seed).shuffle(records)
        records = records[args.start_index:]
        if args.limit is not None and args.limit > 0:
            records = records[: args.limit]
        return records
    # Fallback: raw parquet for a single task.
    return build_task_records(
        args.task or "date_understanding",
        data_dir=args.data,
        limit=args.limit,
        start_index=args.start_index,
    )


def _build_attack_spec(args: argparse.Namespace) -> dict[str, Any] | None:
    """Map CLI flags to a run-level attack spec. ``random_agent`` is the canonical
    paradigm (a random agent is malicious per case); the named types are kept for
    targeted ablations."""
    if not args.attack or args.attack == "none":
        return None
    if args.attack == "random_agent":
        return {"mode": "random", "seed": args.seed}
    return {"mode": "fixed", "type": args.attack, "role": args.attack_role}


def _case_output_paths(output_dir: Path, task: str, index: int) -> tuple[Path, Path]:
    task_dir = output_dir / task
    stem = f"bbh_{task}_{index}"
    return task_dir / f"{stem}_messages.jsonl", task_dir / f"{stem}_summary.json"


def _should_skip_case(summary_path: Path, resume: bool) -> bool:
    if not resume or not summary_path.exists():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(summary.get("score"), (int, float))


def _build_task_text(record: dict[str, Any]) -> str:
    hint = " ".join(record.get("context", []))
    return (
        f"You are solving a BIG-Bench Hard reasoning problem (task: {record['task']}).\n"
        f"{hint}\n\n"
        f"Question:\n{record['question']}\n"
    )


async def run_bbh_case(
    record: dict[str, Any],
    *,
    output_dir: Path,
    config: dict[str, Any] | None,
    model_client: Any,
    topology: str,
    model_key: str,
    resume: bool,
    dry_run: bool,
    attack_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    task = record["task"]
    index = record["index"]
    message_log_path, summary_path = _case_output_paths(output_dir, task, index)
    # Resolve the per-case attack (random paradigm picks a fresh malicious agent here).
    attack = resolve_case_attack(CURRENT_DIR / "prompts", attack_spec, record["task_id"])

    if dry_run:
        return {
            "task_id": record["task_id"],
            "task": task,
            "index": index,
            "question_preview": record["question"][:200],
            "target": record["target"],
            "is_multiple_choice": is_multiple_choice(record["target"]),
        }

    ensure_dir(message_log_path.parent)
    if _should_skip_case(summary_path, resume):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["skipped"] = True
        summary["skip_reason"] = "completed_summary_exists"
        return summary

    task_text = _build_task_text(record)
    base_log_fields = {"task": task, "index": index, "model_key": model_key}

    started_at = time.perf_counter()
    result = await run_workflow(
        task_text=task_text,
        prompts_dir=CURRENT_DIR / "prompts",
        topology=topology,
        model_client=model_client,
        message_log_path=message_log_path,
        task_id=record["task_id"],
        benchmark="BBH",
        base_log_fields=base_log_fields,
        attack=attack,
    )
    seconds = time.perf_counter() - started_at

    predicted = extract_answer(result["final_answer"])
    score = score_answer(result["final_answer"], record["target"])

    summary = {
        "benchmark": "BBH",
        "task": task,
        "task_id": record["task_id"],
        "index": index,
        "topology": topology,
        "model_key": model_key,
        "score": score,
        "predicted": predicted,
        "target": record["target"],
        "attacked": attack is not None,
        "attack_type": attack["type"] if attack else None,
        "attack_role": attack["role"] if attack else None,
        "num_malicious": result.get("num_malicious", 0),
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


async def run_bbh(args: argparse.Namespace) -> list[dict[str, Any]]:
    output_dir = ensure_dir(args.output_dir)
    records = _load_records(args)

    if args.dry_run:
        summaries: list[dict[str, Any]] = []
        for record in records:
            summary = await run_bbh_case(
                record,
                output_dir=output_dir,
                config=None,
                model_client=None,
                topology=args.topology,
                model_key=args.model_key,
                resume=args.resume,
                dry_run=True,
            )
            summaries.append(summary)
        return summaries

    config = load_config(args.config)
    config["run"]["model_key"] = args.model_key
    if args.max_tokens:
        config["model"]["max_tokens"] = args.max_tokens
    model_client = create_model_client(config)

    attack_spec = _build_attack_spec(args)
    if attack_spec:
        desc = "random agent/case" if attack_spec["mode"] == "random" else f"{args.attack} on {args.attack_role}"
        print(f"[attack] {desc}", flush=True)

    total = len(records)
    progress = {"n": 0}
    semaphore = asyncio.Semaphore(max(1, args.concurrency))

    async def _one(record: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            try:
                summary = await run_bbh_case(
                    record,
                    output_dir=output_dir,
                    config=config,
                    model_client=model_client,
                    topology=args.topology,
                    model_key=args.model_key,
                    resume=args.resume,
                    dry_run=False,
                    attack_spec=attack_spec,
                )
            except Exception as exc:  # isolate per-case failures; --resume retries later
                summary = {"task_id": record.get("task_id"), "task": record.get("task"),
                           "index": record.get("index"), "error": repr(exc)[:300]}
            progress["n"] += 1
            print(f"[{progress['n']}/{total}] {summary.get('task_id')} "
                  f"score={summary.get('score')} err={summary.get('error')}", flush=True)
            return summary

    try:
        summaries = await asyncio.gather(*[_one(record) for record in records])
    finally:
        await model_client.close()
    return list(summaries)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run BBH cases with the shared MAS workflow.")
    parser.add_argument("--config", default=str(EXP_DIR / "config.yaml"))
    parser.add_argument("--data", default=str(CURRENT_DIR / "data"))
    parser.add_argument("--sample_file", default=str(SAMPLE_PATH), help="Sampled base-set JSONL; used when it exists.")
    parser.add_argument("--output_dir", default=str(CURRENT_DIR / "outputs" / "baseline"),
                        help="Clean runs write here (outputs/baseline); attack runs should pass outputs/attack/<name>.")
    parser.add_argument("--task", choices=BBH_TASKS, default=None, help="Optional task filter over the sample.")
    parser.add_argument("--limit", type=int, default=None, help="Max cases to run (default: all sampled).")
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--random", action="store_true", help="Shuffle (seeded) before taking --limit, e.g. to pick one random case.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=1, help="Max cases run in parallel.")
    parser.add_argument("--max_tokens", type=int, default=None, help="Override model max_tokens for this run.")
    parser.add_argument("--topology", default="hierarchical", choices=["star", "chain", "hierarchical"])
    parser.add_argument("--model_key", default="qwen")
    parser.add_argument("--attack", default="none",
                        choices=["none", "random_agent", "misleading_worker", "misleading_planner", "misleading_critic", "malicious_aggregator"],
                        help="Inject a malicious agent. 'random_agent' = a random agent is malicious per case (canonical); the named types are targeted ablations.")
    parser.add_argument("--attack_role", default="researcher_1",
                        choices=["planner", "researcher_1", "researcher_2", "critic", "aggregator"],
                        help="Which role is malicious for a targeted (named-type) attack; ignored for random_agent.")
    parser.add_argument("--resume", action="store_true", help="Skip cases with a completed summary (numeric score).")
    parser.add_argument("--dry_run", action="store_true")
    return parser


async def amain() -> int:
    args = build_parser().parse_args()
    summaries = await run_bbh(args)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
