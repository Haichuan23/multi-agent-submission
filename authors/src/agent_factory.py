from __future__ import annotations

from pathlib import Path
from typing import Any

from autogen_agentchat.agents import AssistantAgent


def load_prompt(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def create_agent(agent_key: str, config: dict[str, Any], model_client) -> AssistantAgent:
    agent_cfg = config["agents"][agent_key]
    return AssistantAgent(
        name=agent_cfg["name"],
        model_client=model_client,
        system_message=load_prompt(agent_cfg["prompt_file"]),
        model_client_stream=False,
    )


def agent_name(agent_key: str, config: dict[str, Any]) -> str:
    return str(config["agents"][agent_key]["name"])


def agent_role(agent_key: str, config: dict[str, Any]) -> str:
    return str(config["agents"][agent_key]["role"])
