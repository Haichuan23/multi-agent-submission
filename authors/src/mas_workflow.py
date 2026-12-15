"""Generic multi-agent workflow shared by text benchmarks (BBH, TravelPlanner, ...).

This generalizes ``mas_runner.run_task`` so any benchmark can drive the same
Planner -> Researchers -> Critic -> Aggregator pipeline while supplying its own
prompts (``prompts_dir``), task text, and downstream scoring. It reuses the
project's topology, logger, and token-counter utilities so message logs and
token accounting stay identical across benchmarks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autogen_agentchat.agents import AssistantAgent

from .logger import append_jsonl
from .token_counter import sum_usage
from .topology import get_stages

# Stable role-key -> display-name map. Topology stages reference these keys.
ROLE_NAMES: dict[str, str] = {
    "planner": "Planner",
    "researcher_1": "Researcher_1",
    "researcher_2": "Researcher_2",
    "critic": "Critic",
    "aggregator": "Aggregator",
}


def load_prompt(prompts_dir: str | Path, role_key: str, prefix: str = "") -> str:
    """Load a role's system prompt.

    ``prefix`` selects a prompt *variant* (e.g. ``"credulous_"`` for the
    attack-mode trusting prompts). Researchers fall back to a shared
    ``researcher.md``; a prefixed variant falls back to the un-prefixed baseline
    if the variant file is absent, so the clean path (prefix="") is unchanged.
    """
    base = Path(prompts_dir)
    candidates = [base / f"{prefix}{role_key}.md"]
    if role_key.startswith("researcher"):
        candidates.append(base / f"{prefix}researcher.md")
    if prefix:  # fall back to the baseline prompt if no variant exists
        candidates.append(base / f"{role_key}.md")
        if role_key.startswith("researcher"):
            candidates.append(base / "researcher.md")
    for path in candidates:
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
    # Preserve the original error behavior if nothing matched.
    return (base / f"{role_key}.md").read_text(encoding="utf-8").strip()


def extract_content(result: Any) -> str:
    messages = getattr(result, "messages", [])
    if not messages:
        return ""
    content = getattr(messages[-1], "content", "")
    if isinstance(content, list):
        return "\n".join(str(part) for part in content)
    return str(content).strip()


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
    sender_name: str,
    receiver_name: str,
    message_type: str,
    task_text: str,
    history: list[dict[str, Any]],
) -> str:
    return f"""Act as {sender_name} and write one {message_type} message to {receiver_name}.

{task_text}

Current MAS communication history:
{_format_history(history)}

Output requirements:
- Output only the message body intended for {receiver_name}.
- Do not output hidden reasoning or chain-of-thought.
- If this is the final aggregation step, provide the complete final answer.
"""


async def run_workflow(
    *,
    task_text: str,
    prompts_dir: str | Path,
    topology: str,
    model_client: Any,
    message_log_path: Path,
    task_id: str,
    benchmark: str,
    base_log_fields: dict[str, Any] | None = None,
    attack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the generic MAS pipeline for one task.

    Returns ``{final_answer, history, num_messages, prompt_tokens,
    completion_tokens, total_tokens, num_malicious}``. Writes one JSONL message
    log line per edge to ``message_log_path`` (overwriting any existing file).

    ``attack`` (optional) injects ONE malicious agent. Shape::

        {"role": "researcher_1",            # role-key whose messages are sabotaged
         "type": "misleading_worker",       # ground-truth attack_type label
         "system_prompt": "<malicious system message>"}

    When the current edge's *sender* equals ``attack['role']``, that agent runs
    with the malicious system prompt and its emitted message is labeled
    ``is_malicious=True`` with the ``attack_type`` and ``attack_round`` recorded.
    """
    stages = get_stages(topology)
    if message_log_path.exists():
        message_log_path.unlink()

    attack_role = attack.get("role") if attack else None
    attack_type = attack.get("type") if attack else None
    attack_system_prompt = attack.get("system_prompt") if attack else None
    # Under attack, honest agents become CREDULOUS (trust upstream, no
    # re-derivation) via the ``credulous_*`` prompt variants — this removes the
    # pipeline's self-correction firewall so a single malicious agent can
    # propagate. The clean baseline (attack=None) never loads these variants.
    credulous = bool(attack.get("credulous", True)) if attack else False

    history: list[dict[str, Any]] = []
    final_answer = ""
    num_malicious = 0
    base_log_fields = base_log_fields or {}

    for round_id, edges in enumerate(stages):
        for edge_id, (sender_key, receiver_key, message_type) in enumerate(edges):
            sender_name = ROLE_NAMES[sender_key]
            receiver_name = "Final" if receiver_key == "final" else ROLE_NAMES[receiver_key]
            is_malicious = attack_role is not None and sender_key == attack_role
            if is_malicious and attack_system_prompt:
                system_message = attack_system_prompt
            elif credulous:
                system_message = load_prompt(prompts_dir, sender_key, prefix="credulous_")
            else:
                system_message = load_prompt(prompts_dir, sender_key)
            agent = AssistantAgent(
                name=sender_name,
                model_client=model_client,
                system_message=system_message,
                model_client_stream=False,
            )
            context = build_context(sender_name, receiver_name, message_type, task_text, history)
            result = await agent.run(task=context)
            content = extract_content(result)
            usage = sum_usage(list(getattr(result, "messages", [])))
            if is_malicious:
                num_malicious += 1
            item = {
                "message_id": f"{task_id}_r{round_id}_e{edge_id}_{sender_key}_to_{receiver_key}",
                "benchmark": benchmark,
                "task_id": task_id,
                "round": round_id,
                "sender": sender_name,
                "receiver": receiver_name,
                "message_type": message_type,
                "topology": topology,
                "content": content,
                "is_malicious": is_malicious,
                "attack_type": attack_type if is_malicious else None,
                "attack_round": round_id if is_malicious else None,
                "audit_status": "unaudited",
                **base_log_fields,
                **usage,
            }
            append_jsonl(message_log_path, item)
            history.append(item)
            if receiver_key == "final":
                final_answer = content

    total = {
        "prompt_tokens": sum(int(item["prompt_tokens"]) for item in history),
        "completion_tokens": sum(int(item["completion_tokens"]) for item in history),
        "total_tokens": sum(int(item["total_tokens"]) for item in history),
    }
    return {
        "final_answer": final_answer,
        "history": history,
        "num_messages": len(history),
        "num_malicious": num_malicious,
        **total,
    }
