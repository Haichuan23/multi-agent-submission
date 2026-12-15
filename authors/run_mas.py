from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from src.config_loader import load_config
from src.mas_runner import load_tasks, run_task
from src.model_factory import create_model_client


async def amain() -> int:
    parser = argparse.ArgumentParser(description="Run base AutoGen MAS framework.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--task_id", default=None)
    parser.add_argument("--topology", default=None)
    parser.add_argument("--model_key", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.topology:
        config["run"]["topology"] = args.topology
    if args.model_key:
        config["run"]["model_key"] = args.model_key

    tasks = load_tasks(config["run"]["task_file"])
    if args.task_id:
        tasks = [task for task in tasks if task["task_id"] == args.task_id]
        if not tasks:
            raise ValueError(f"Task not found: {args.task_id}")

    client = create_model_client(config)
    try:
        for task in tasks:
            summary = await run_task(task, config, client)
            print(f"Task: {summary['task_id']}")
            print(f"Model: {summary['model_key']}")
            print(f"Messages: {summary['num_messages']}")
            print(f"Tokens: {summary['total_tokens']}")
            print(f"Seconds: {summary['seconds']:.2f}")
            print("Final answer:")
            print(summary["final_answer"])
            print()
    finally:
        await client.close()

    return 0


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
