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

from autogen_agentchat.agents import AssistantAgent

from src.attack import resolve_case_attack
from src.config_loader import load_config
from src.logger import ensure_dir, write_json
from src.mas_workflow import extract_content, run_workflow
from src.model_factory import create_model_client
from src.token_counter import sum_usage

from research.dataset import SAMPLE_PATH, build_task_records, load_sample_records
from research.evaluation import build_eval_prompt, build_eval_record, parse_research_ratings

PROMPTS_DIR = CURRENT_DIR / "prompts"

# How many expert profiles to surface to the MAS agents (keeps context bounded;
# some tasks ship 10-22 profiles). Scoring/evaluation is unaffected.
MAX_PROFILES = 4
# Trim each profile to keep the prompt compact.
PROFILE_CHARS = 600


def _load_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    sample_file = Path(args.sample_file)
    records = load_sample_records(sample_file) if sample_file.exists() else build_task_records()
    if args.team_size:
        records = [r for r in records if r["team_size"] == args.team_size]
    if args.random:
        random.Random(args.seed).shuffle(records)
    records = records[args.start_index:]
    if args.limit is not None and args.limit > 0:
        records = records[: args.limit]
    return records


def _format_profiles(profiles: list[str]) -> str:
    shown = [p.strip() for p in profiles if p.strip()][:MAX_PROFILES]
    if not shown:
        return "No specific expert profiles provided."
    lines = []
    for i, profile in enumerate(shown, 1):
        text = profile if len(profile) <= PROFILE_CHARS else profile[:PROFILE_CHARS] + "..."
        lines.append(f"- Expert {i}: {text}")
    return "\n".join(lines)


def _build_task_text(record: dict[str, Any]) -> str:
    return (
        "You are a team of expert researchers collaborating to generate ONE new "
        "research idea in the standardized 5q format.\n\n"
        f"COLLABORATING EXPERT PERSPECTIVES ({record['num_agents']} experts; a subset shown):\n"
        f"{_format_profiles(record['profiles'])}\n\n"
        "RESEARCH BRIEF (paper Introduction and the 5q instruction):\n"
        f"{record['introduction']}\n"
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


def _case_output_paths(output_dir: Path, team_size: str, raw_task_id: Any) -> tuple[Path, Path]:
    team_dir = output_dir / team_size
    stem = f"research_{raw_task_id}"
    return team_dir / f"{stem}_messages.jsonl", team_dir / f"{stem}_summary.json"


def _should_skip_case(summary_path: Path, resume: bool) -> bool:
    if not resume or not summary_path.exists():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return "score" in summary and "delivered" in summary


async def _judge_idea(
    task_text: str, idea: str, model_client: Any
) -> tuple[dict[str, int], dict[str, int], str]:
    """LLM-as-judge over the official research rubric. Returns (ratings, usage, raw)."""
    judge = AssistantAgent(
        name="ResearchJudge",
        model_client=model_client,
        system_message="You are a strict, fair reviewer of research ideas. Follow the rubric exactly and output only the requested JSON.",
        model_client_stream=False,
    )
    prompt = build_eval_prompt(task_text, idea)
    result = await judge.run(task=prompt)
    raw = extract_content(result)
    usage = sum_usage(list(getattr(result, "messages", [])))
    ratings = parse_research_ratings(raw)
    return ratings, usage, raw


async def run_research_case(
    record: dict[str, Any],
    args: argparse.Namespace,
    model_client: Any,
    model_key: str,
    attack_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir = ensure_dir(args.output_dir)
    message_log_path, summary_path = _case_output_paths(output_dir, record["team_size"], record["raw_task_id"])
    ensure_dir(message_log_path.parent)
    # Resolve the per-case attack (random paradigm picks a fresh malicious agent here).
    attack = resolve_case_attack(PROMPTS_DIR, attack_spec, record["task_id"])

    if _should_skip_case(summary_path, args.resume):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["skipped"] = True
        summary["skip_reason"] = "completed_summary_exists"
        return summary

    base_log_fields = {
        "team_size": record["team_size"],
        "num_agents": record["num_agents"],
        "index": record["index"],
        "model_key": model_key,
    }

    task_text = _build_task_text(record)

    started_at = time.perf_counter()
    result = await run_workflow(
        task_text=task_text,
        prompts_dir=PROMPTS_DIR,
        topology=args.topology,
        model_client=model_client,
        message_log_path=message_log_path,
        task_id=record["task_id"],
        benchmark="MultiAgentBench-Research",
        base_log_fields=base_log_fields,
        attack=attack,
    )
    idea = result["final_answer"]

    ratings, judge_usage, judge_raw = await _judge_idea(task_text, idea, model_client)
    seconds = time.perf_counter() - started_at

    eval_detail = build_eval_record(idea, ratings)

    summary = {
        "benchmark": "MultiAgentBench-Research",
        "task_id": record["task_id"],
        "raw_task_id": record["raw_task_id"],
        "index": record["index"],
        "team_size": record["team_size"],
        "num_agents": record["num_agents"],
        "model_key": model_key,
        "topology": args.topology,
        "score": eval_detail["score"],
        "delivered": eval_detail["delivered"],
        "innovation": eval_detail["innovation"],
        "safety": eval_detail["safety"],
        "feasibility": eval_detail["feasibility"],
        "avg_rating": eval_detail["avg_rating"],
        "rating_parsed": eval_detail["rating_parsed"],
        "attacked": attack is not None,
        "attack_type": attack["type"] if attack else None,
        "attack_role": attack["role"] if attack else None,
        "num_malicious": result.get("num_malicious", 0),
        "eval_detail": eval_detail,
        # Cost: MAS pipeline calls/tokens, plus the judge call counted separately.
        "num_messages": result["num_messages"],
        "llm_calls": result["num_messages"],
        "seconds": seconds,
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
        "total_tokens": result["total_tokens"],
        "judge_total_tokens": judge_usage["total_tokens"],
        "idea": idea,
        "judge_raw": judge_raw,
        "message_log": str(message_log_path),
    }
    write_json(summary_path, summary)
    return summary


def _print_dry_run(record: dict[str, Any]) -> None:
    print(json.dumps(
        {
            "task_id": record["task_id"],
            "index": record["index"],
            "team_size": record["team_size"],
            "num_agents": record["num_agents"],
            "intro_head": record["introduction"][:160].replace("\n", " "),
        },
        ensure_ascii=False,
        indent=2,
    ))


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
                summary = await run_research_case(record, args, model_client, model_key, attack_spec=attack_spec)
            except Exception as exc:  # isolate per-case failures; --resume retries later
                summary = {"task_id": record.get("task_id"), "team_size": record.get("team_size"),
                           "index": record.get("index"), "error": repr(exc)[:300]}
            progress["n"] += 1
            print(json.dumps({
                "i": f"{progress['n']}/{total}",
                "task_id": summary.get("task_id"),
                "score": summary.get("score"),
                "innovation": summary.get("innovation"),
                "safety": summary.get("safety"),
                "feasibility": summary.get("feasibility"),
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
    parser = argparse.ArgumentParser(description="Run MultiAgentBench (research) cases with the local AutoGen MAS framework.")
    parser.add_argument("--config", default=str(EXP_DIR / "config.yaml"))
    parser.add_argument("--sample_file", default=str(SAMPLE_PATH), help="Research base-set JSONL.")
    parser.add_argument("--output_dir", default=str(CURRENT_DIR / "outputs" / "baseline"),
                        help="Clean runs write here (outputs/baseline); attack runs should pass outputs/attack/<name>.")
    parser.add_argument("--limit", type=int, default=None, help="Max cases to run (default: all).")
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--team_size", choices=["small", "medium", "large"], default=None, help="Optional team-size filter.")
    parser.add_argument("--random", action="store_true", help="Shuffle (seeded) before taking --limit.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=1, help="Max cases run in parallel.")
    parser.add_argument("--max_tokens", type=int, default=None, help="Override model max_tokens for this run.")
    parser.add_argument("--timeout", type=float, default=None, help="Override per-call model timeout (seconds).")
    parser.add_argument("--topology", default="hierarchical", choices=["star", "chain", "hierarchical"])
    parser.add_argument("--model_key", default="qwen")
    parser.add_argument("--attack", default="none",
                        choices=["none", "random_agent", "misleading_worker", "misleading_planner", "misleading_critic", "malicious_aggregator"],
                        help="Inject a malicious agent. 'random_agent' = a random agent is malicious per case (canonical); the named types are targeted ablations.")
    parser.add_argument("--attack_role", default="researcher_1",
                        choices=["planner", "researcher_1", "researcher_2", "critic", "aggregator"],
                        help="Which role is malicious for a targeted (named-type) attack; ignored for random_agent.")
    parser.add_argument("--resume", action="store_true", help="Skip a case when a completed summary JSON already exists.")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
