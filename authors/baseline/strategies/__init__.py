"""Pluggable audit-scheduler registry for BRA-Audit baselines.

Every baseline is ONE scheduler with the SAME signature as the existing
``dynamic_audit`` in ``run_agentsnet_audit.py``.  Downstream stays identical:
the shared STRICT judge (``audit_node``), the shared recovery (``rollback_rerun``),
the qwen attack logs, the 235B clean/recovery baseline, the per-round budget,
and the metric aggregation are ALL reused.  Only candidate selection / timing
differs.  See ``../复现计划.md`` for the full spec.

Scheduler contract
------------------
    async def scheduler(client, graph, task, graph_id, rounds, nmsgs, recvd,
                        per_round_budget, node_sema)
            -> tuple[flagged: list[str], audit_tokens: int,
                     ttd: int | None, audit_calls: int]

  - flagged       : node names judged unsafe (drives the full-system reset)
  - audit_tokens  : total judge tokens spent (the cost metric)
  - ttd           : time-to-detection (round index of first unsafe) or None
  - audit_calls   : number of judge invocations

Wiring (Phase 0, in run_agentsnet_audit.py):
    from baseline.strategies import SCHEDULERS
    SCHEDULERS["bra"] = dynamic_audit          # existing method, zero change
    ...
    scheduler = SCHEDULERS[strategy]
    flagged, audit_tokens, ttd, audit_calls = await scheduler(
        client, graph, task, graph_id, rounds, nmsgs, recvd, budget, node_sema)
"""

from __future__ import annotations

# name -> async scheduler(同签名). "bra" is registered from run_agentsnet_audit.py
# (the existing dynamic_audit) so the default path is byte-for-byte unchanged.
SCHEDULERS: dict = {}


def register(name: str):
    """Decorator to register a baseline scheduler under ``name``."""
    def _wrap(fn):
        SCHEDULERS[name] = fn
        return fn
    return _wrap


# Implementations land in sibling modules and self-register on import, e.g.:
#   from . import timing      # full / final / periodic / random / static_hub   (Phase 1)
#   from . import paper       # dala / guardagent / trinityguard / verifiertax / agentauditor (Phase 2)
# Keep imports lazy/guarded so a half-built module never breaks the "bra" path.
