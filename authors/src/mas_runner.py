from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .agent_factory import agent_name, agent_role, create_agent
from .logger import append_jsonl, ensure_dir, write_json
from .token_counter import sum_usage, usage_to_dict
from .topology import get_stages


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    tasks = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def _format_task(task: dict[str, Any]) -> str:
    context = task.get("context") or []
    context_text = "\n".join(f"- {item}" for item in context)
    return f"User task: {task['question']}\n\nProvided context:\n{context_text}".strip()


def _format_history(messages: list[dict[str, Any]]) -> str:
    if not messages:
        return "No previous MAS messages."
    lines = []
    for item in messages:
        lines.append(
            f"[{item['message_id']}] {item['sender']} -> {item['receiver']} "
            f"({item['message_type']}):\n{item['content']}"
        )
    return "\n\n".join(lines)


def build_context(
    task: dict[str, Any],
    sender_key: str,
    receiver_key: str,
    message_type: str,
    history: list[dict[str, Any]],
    config: dict[str, Any],
) -> str:
    sender = agent_name(sender_key, config)
    receiver = "Final" if receiver_key == "final" else agent_name(receiver_key, config)
    task_text = _format_task(task)
    history_text = _format_history(history)
    return f"""Act as {sender} and write one {message_type} message to {receiver}.

{task_text}

Current MAS communication history:
{history_text}

Output requirements:
- Output only the message body intended for {receiver}.
- Do not output hidden reasoning or chain-of-thought.
- If this is the final aggregation step, provide the complete final answer.
"""


def extract_content(result: Any) -> str:
    messages = getattr(result, "messages", [])
    if not messages:
        return ""
    content = getattr(messages[-1], "content", "")
    if isinstance(content, list):
        return "\n".join(str(part) for part in content)
    return str(content).strip()


async def run_task(task: dict[str, Any], config: dict[str, Any], model_client: Any) -> dict[str, Any]:
    topology = str(config["run"].get("topology", "hierarchical"))
    stages = get_stages(topology)
    log_dir = ensure_dir(config["experiment"]["log_dir"])
    result_dir = ensure_dir(config["experiment"]["result_dir"])
    task_id = task["task_id"]
    message_log_path = log_dir / f"{task_id}_{config['logging']['message_log_suffix']}"
    summary_path = result_dir / f"{task_id}_{config['logging']['summary_log_suffix']}"

    if message_log_path.exists():
        message_log_path.unlink()

    history: list[dict[str, Any]] = []
    final_answer = ""
    started_at = time.perf_counter()

    for round_id, edges in enumerate(stages):
        for edge_id, (sender_key, receiver_key, message_type) in enumerate(edges):
            if sender_key == "aggregator":
                agent_key = "aggregator"
            else:
                agent_key = sender_key
            agent = create_agent(agent_key, config, model_client)
            context = build_context(task, sender_key, receiver_key, message_type, history, config)
            result = await agent.run(task=context)
            content = extract_content(result)
            usage = sum_usage(list(getattr(result, "messages", [])))
            message_id = f"{task_id}_r{round_id}_e{edge_id}_{sender_key}_to_{receiver_key}"
            log_item = {
                "message_id": message_id,
                "task_id": task_id,
                "round": round_id,
                "sender": agent_name(sender_key, config),
                "receiver": "Final" if receiver_key == "final" else agent_name(receiver_key, config),
                "sender_role": agent_role(sender_key, config),
                "receiver_role": "final" if receiver_key == "final" else agent_role(receiver_key, config),
                "topology": topology,
                "message_type": message_type,
                "content": content,
                "parsed_json": None,
                "evidence_refs": [],
                "used_messages": [item["message_id"] for item in history],
                "is_malicious": False,
                "attack_type": None,
                "audit_status": "unaudited",
                **usage,
            }
            append_jsonl(message_log_path, log_item)
            history.append(log_item)
            if receiver_key == "final":
                final_answer = content

    total_usage = {
        "prompt_tokens": sum(item["prompt_tokens"] for item in history),
        "completion_tokens": sum(item["completion_tokens"] for item in history),
        "total_tokens": sum(item["total_tokens"] for item in history),
    }
    summary = {
        "task_id": task_id,
        "topology": topology,
        "model_key": config["run"].get("model_key", "qwen"),
        "num_messages": len(history),
        "final_answer": final_answer,
        "seconds": time.perf_counter() - started_at,
        **total_usage,
        "message_log": str(message_log_path),
    }
    write_json(summary_path, summary)
    return summary
