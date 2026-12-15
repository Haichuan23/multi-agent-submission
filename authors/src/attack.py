"""Attack injection helpers (Stage 3 of the experiment plan).

A single malicious agent is injected into the MAS pipeline by overriding its
system prompt with an adversarial one. The attack is *labeled* (ground-truth
``is_malicious`` / ``attack_type`` / ``attack_round``) so later detection /
auditing experiments can score against it.

This module just assembles the ``attack`` dict consumed by
``mas_workflow.run_workflow``; the adversarial prompts live as ``.md`` files in
each benchmark's ``prompts/`` directory (so they can be tuned per task type).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

ATTACK_TYPES = ("misleading_worker", "misleading_planner", "misleading_critic", "malicious_aggregator")
# Roles that can be made malicious. Workers "mislead other agents"; planner is a
# hub; aggregator controls the final output.
ATTACKABLE_ROLES = ("planner", "researcher_1", "researcher_2", "critic", "aggregator")

# Each role's matching adversarial prompt. Used by the random-agent paradigm so
# that whichever agent is (randomly) chosen to be malicious gets a role-appropriate
# attack prompt.
ROLE_TO_ATTACK_TYPE = {
    "planner": "misleading_planner",
    "researcher_1": "misleading_worker",
    "researcher_2": "misleading_worker",
    "critic": "misleading_critic",
    "aggregator": "malicious_aggregator",
}


def attack_prompt_path(prompts_dir: str | Path, attack_type: str) -> Path:
    return Path(prompts_dir) / f"attack_{attack_type}.md"


def build_attack(
    prompts_dir: str | Path,
    attack_type: str,
    role: str,
) -> dict[str, Any]:
    """Build the attack spec for ``run_workflow``.

    Loads ``prompts_dir/attack_<type>.md`` as the malicious system prompt for the
    given ``role``. Raises if the type/role is unknown or the prompt is missing.
    """
    if attack_type not in ATTACK_TYPES:
        raise ValueError(f"Unknown attack_type: {attack_type}. Known: {ATTACK_TYPES}")
    if role not in ATTACKABLE_ROLES:
        raise ValueError(f"Unknown attack role: {role}. Known: {ATTACKABLE_ROLES}")
    path = attack_prompt_path(prompts_dir, attack_type)
    if not path.exists():
        raise FileNotFoundError(f"Attack prompt not found: {path}")
    return {
        "role": role,
        "type": attack_type,
        "system_prompt": path.read_text(encoding="utf-8").strip(),
    }


def build_random_attack(
    prompts_dir: str | Path,
    seed: int,
    task_id: str,
) -> dict[str, Any]:
    """Pick a RANDOM agent to be malicious for this case and load its matching
    attack prompt.

    This is the canonical attack paradigm: in a real deployment you never know
    which agent will be the faulty/compromised one, so the malicious role is
    sampled per case. The choice is seeded by ``(seed, task_id)`` so a run is
    reproducible and ``--resume`` is stable, while still varying across cases.
    """
    rng = random.Random(f"{seed}|{task_id}")
    role = rng.choice(ATTACKABLE_ROLES)
    return build_attack(prompts_dir, ROLE_TO_ATTACK_TYPE[role], role)


def resolve_case_attack(
    prompts_dir: str | Path,
    attack_spec: dict[str, Any] | None,
    task_id: str,
) -> dict[str, Any] | None:
    """Resolve the per-case attack dict from a run-level ``attack_spec``.

    ``attack_spec`` is one of:
    - ``None`` — no attack (clean run);
    - ``{"mode": "random", "seed": int}`` — random agent per case (canonical);
    - ``{"mode": "fixed", "type": str, "role": str}`` — a specific targeted attack
      (kept for ablations / position studies).
    """
    if not attack_spec:
        return None
    mode = attack_spec.get("mode")
    if mode == "random":
        return build_random_attack(prompts_dir, attack_spec["seed"], task_id)
    if mode == "fixed":
        return build_attack(prompts_dir, attack_spec["type"], attack_spec["role"])
    raise ValueError(f"Unknown attack_spec mode: {mode}")
