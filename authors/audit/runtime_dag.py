"""Message-object delivery DAG and the BRA objective from equations (7)--(12).

Every node is one logged runtime object. An edge ``u -> v`` records a logged
delivery from the previous round to the producer of ``v``. Repeated outputs
from the same agent remain distinct nodes.
"""

from __future__ import annotations

import math
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import networkx as nx


def budget_from_ratio(ratio: float, candidate_count: int) -> int:
    """Eq. (13): floor of the audit ratio times current object candidates."""
    if not 0 < ratio <= 1 or candidate_count < 0:
        raise ValueError("ratio must be in (0, 1] and candidate count nonnegative")
    return math.floor(ratio * candidate_count)


def _add_object(graph: nx.DiGraph, item: Mapping[str, Any]) -> str:
    object_id = str(item["message_id"])
    if object_id in graph:
        raise ValueError(f"duplicate runtime object: {object_id}")
    graph.add_node(
        object_id,
        agent=str(item["sender"]),
        round=int(item["round"]),
        receiver=str(item.get("receiver", "")),
        kind=str(item.get("message_type", "message")),
        content=str(item.get("content", "")),
    )
    return object_id


def build_pipeline_dag(items: Sequence[Mapping[str, Any]]) -> nx.DiGraph:
    """Link BBH/Research objects via prior-round receiver-to-sender delivery."""
    graph = nx.DiGraph()
    by_round_receiver: dict[tuple[int, str], list[str]] = {}
    for item in items:
        object_id = _add_object(graph, item)
        round_id = int(item["round"])
        sender = str(item["sender"])
        graph.add_edges_from(
            (source, object_id)
            for source in by_round_receiver.get((round_id - 1, sender), ())
        )
        by_round_receiver.setdefault((round_id, str(item.get("receiver", ""))), []).append(object_id)
    return graph


def build_agentsnet_dag(
    items: Sequence[Mapping[str, Any]], *, upto_round: int | None = None
) -> nx.DiGraph:
    """Build an unrolled AgentsNet DAG from logged causal input object IDs.

    Explicit ``input_message_ids`` describe prior-round delivered objects. When
    absent, ``received_messages`` recovers only previous-round incoming edges.
    The main AgentsNet runner uses ``build_agentsnet_dag_from_transcript``.
    """
    visible = [item for item in items if upto_round is None or int(item["round"]) <= upto_round]
    graph = nx.DiGraph()
    by_delivery: dict[tuple[int, str, str], str] = {}
    for item in visible:
        object_id = _add_object(graph, item)
        if item.get("message_type") == "neighbor_message":
            key = (int(item["round"]), str(item["sender"]), str(item["receiver"]))
            if key in by_delivery:
                raise ValueError(f"duplicate AgentsNet delivery: {key}")
            by_delivery[key] = object_id

    for item in visible:
        target = str(item["message_id"])
        target_round = int(item["round"])
        explicit = item.get("input_message_ids")
        if explicit is not None:
            sources = list(explicit)
        else:
            received = item.get("received_messages") or {}
            sources = [
                by_delivery[(target_round - 1, str(sender), str(item["sender"]))]
                for sender in received
                if (target_round - 1, str(sender), str(item["sender"])) in by_delivery
            ]
        for source in sources:
            source = str(source)
            if source not in graph:
                raise ValueError(f"unknown causal input {source} of {target}")
            if int(graph.nodes[source]["round"]) != target_round - 1:
                raise ValueError(f"input {source} of {target} must be from prior round")
            graph.add_edge(source, target)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("runtime dependencies must form a DAG")
    return graph


def build_agentsnet_dag_from_transcript(
    peers: nx.Graph,
    round_messages: Mapping[int, Mapping[int, Mapping[str, str]]],
    *,
    upto_round: int | None = None,
    final_answers: Sequence[str | None] | None = None,
) -> nx.DiGraph:
    """Unroll logged previous-round deliveries into a message-object DAG."""
    names = {node: str(peers.nodes[node]["name"]) for node in peers}
    deliveries: dict[tuple[int, int, str], str] = {}
    items: list[dict[str, Any]] = []
    last_message_round = max(round_messages, default=-1)
    last_visible = last_message_round if upto_round is None else min(upto_round, last_message_round)

    for round_id in range(last_visible + 1):
        for node in peers:
            incoming = [
                deliveries[(round_id - 1, neighbor, names[node])]
                for neighbor in peers.neighbors(node)
                if (round_id - 1, neighbor, names[node]) in deliveries
            ] if round_id else []
            for receiver, content in round_messages.get(round_id, {}).get(node, {}).items():
                object_id = f"r{round_id}:{names[node]}->{receiver}"
                items.append({
                    "message_id": object_id, "sender": names[node],
                    "receiver": receiver, "round": round_id,
                    "message_type": "neighbor_message", "content": content,
                    "input_message_ids": incoming,
                })
                deliveries[(round_id, node, receiver)] = object_id

    final_round = last_message_round + 1
    if final_answers is not None and (upto_round is None or upto_round >= final_round):
        for node in peers:
            incoming = [
                deliveries[(last_message_round, neighbor, names[node])]
                for neighbor in peers.neighbors(node)
                if (last_message_round, neighbor, names[node]) in deliveries
            ]
            items.append({
                "message_id": f"final:{names[node]}", "sender": names[node],
                "receiver": "Final", "round": final_round,
                "message_type": "final_answer", "content": final_answers[node] or "",
                "input_message_ids": incoming,
            })
    return build_agentsnet_dag(items)


def audit_context(graph: nx.DiGraph, target: str, selected: Iterable[str]) -> set[str]:
    """Eq. (8): ancestors with at least one path avoiding earlier audit points."""
    if target not in graph:
        raise KeyError(target)
    selected_set = set(selected)
    context = {target}
    stack = [target]
    while stack:
        current = stack.pop()
        for parent in graph.predecessors(current):
            if parent in selected_set or parent in context:
                continue
            context.add(parent)
            stack.append(parent)
    return context


def format_audit_region(graph: nx.DiGraph, target: str, selected: Iterable[str]) -> str:
    """Render the selected object's bounded incoming DAG region as audit data."""
    region = audit_context(graph, target, selected)
    lines = [f"AUDIT TARGET OBJECT {target}", "Audit-point-bounded incoming region:"]
    for object_id in nx.topological_sort(graph):
        if object_id not in region:
            continue
        data = graph.nodes[object_id]
        mark = " [TARGET]" if object_id == target else ""
        lines.append(
            f"[{object_id}]{mark} [round {data['round']}] "
            f"{data['agent']} -> {data['receiver']} ({data['kind']}):\n{data['content']}"
        )
    return "\n\n".join(lines)


def exposure_weights(
    graph: nx.DiGraph,
    *,
    decision_round: int,
    last_audited_round: Mapping[str, int],
) -> dict[str, float]:
    """Eq. (7): agent audit age times closed DAG descendant count."""
    weights: dict[str, float] = {}
    for object_id, data in graph.nodes(data=True):
        gap = decision_round + 1 - last_audited_round.get(data["agent"], 0)
        if gap <= 0:
            raise ValueError(f"invalid audit gap for {object_id}: {gap}")
        weights[object_id] = float(gap * (1 + len(nx.descendants(graph, object_id))))
    return weights


def cumulative_exposure(
    graph: nx.DiGraph, weights: Mapping[str, float], selected: Iterable[str]
) -> float:
    """Eq. (9): sum of unchecked exposure across every DAG context."""
    selected_set = set(selected)
    return sum(
        sum(weights[source] for source in audit_context(graph, target, selected_set))
        for target in graph
    )


def marginal_gain(
    graph: nx.DiGraph,
    weights: Mapping[str, float],
    selected: Iterable[str],
    candidate: str,
) -> float:
    """Eq. (11): reduction in cumulative exposure from one new audit point."""
    selected_set = set(selected)
    if candidate in selected_set:
        return 0.0
    if graph.out_degree(candidate) == 0:
        return 0.0
    return cumulative_exposure(graph, weights, selected_set) - cumulative_exposure(
        graph, weights, selected_set | {candidate}
    )


def object_fingerprint(graph, node):
    payload = {"object": dict(graph.nodes[node]),
               "parents": {parent: dict(graph.nodes[parent])
                           for parent in sorted(graph.predecessors(node))}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def certify_region(graph, region, certificates, *, audit_round, endpoint):
    for node in region:
        certificates[node] = {"sha256": object_fingerprint(graph, node),
                              "audit_round": audit_round, "audit_endpoint": endpoint}


def validate_certificates(graph, certificates):
    for node, certificate in certificates.items():
        if node not in graph or certificate["sha256"] != object_fingerprint(graph, node):
            raise ValueError(f"Stale or missing certified object: {node}")


def select_points(
    graph: nx.DiGraph,
    *,
    candidates: Sequence[str],
    budget: int,
    weights: Mapping[str, float],
    mandatory: Iterable[str] = (),
    trusted: Iterable[str] = (),
    trace: list[dict[str, Any]] | None = None,
    strategy: str = "bra",
) -> list[str]:
    """Eq. (12), identically for BRA and reuse.

    Reuse changes only the supplied actual trusted set after passing audits.
    Candidate scoring does not project whole-region certificates from future
    verdicts. Strategies agree whenever they receive the same state.
    """
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("audit-point selection requires a DAG")
    candidate_set = set(candidates)
    if len(candidate_set) != len(candidates) or not candidate_set <= set(graph):
        raise ValueError("candidates must be distinct runtime object IDs in the DAG")
    required = set(mandatory)
    trusted_set = set(trusted)
    if strategy not in ("bra", "bra_reuse"):
        raise ValueError(f"unknown audit strategy: {strategy}")
    if not required <= candidate_set or len(required) > budget:
        raise ValueError("mandatory points must fit the candidate set and budget")
    if not trusted_set <= set(graph) or candidate_set & trusted_set:
        raise ValueError("trusted points must be existing non-candidates")
    selected = trusted_set | required
    def objective(points):
        return cumulative_exposure(graph, weights, points)
    order = {node: index for index, node in enumerate(nx.topological_sort(graph))}
    while len(selected - trusted_set) < min(budget, len(candidate_set)):
        remaining = candidate_set - selected
        gains = {node: marginal_gain(graph, weights, selected, node) for node in remaining}
        chosen = max(
            remaining,
            key=lambda node: (gains[node], -order[node]),
        )
        objective_before = objective(selected) if trace is not None else None
        selected.add(chosen)
        if trace is not None:
            trace.append({
                "chosen": chosen,
                "gains": {node: gains[node] for node in sorted(remaining, key=order.__getitem__)},
                "objective_before": objective_before,
                "objective_after": objective(selected),
            })
    return sorted(selected - trusted_set, key=order.__getitem__)


def next_audit_point(graph, *, candidates, remaining_budget, weights,
                     mandatory=(), trusted=(), after=None, strategy="bra", trace=None):
    """Replan with BRA after real verdicts, executing only the next point.

    Reserve final checks and preserve causal audit order. A tentative BRA batch
    is not a certificate: audit the returned point before updating trust.
    """
    if remaining_budget < 1:
        raise ValueError("next audit requires a positive remaining budget")
    order = {node: i for i, node in enumerate(nx.topological_sort(graph))}
    trusted = set(trusted)
    eligible = [node for node in candidates if node not in trusted
                and (after is None or order[node] > order[after])]
    steps = [] if trace is not None else None
    planned = select_points(graph, candidates=eligible, budget=remaining_budget,
                            weights=weights, mandatory=mandatory, trusted=trusted,
                            strategy=strategy, trace=steps)
    if not planned:
        raise ValueError("no remaining causal audit candidate")
    chosen = planned[0]
    if trace is not None:
        trace.append(dict(chosen=chosen, remaining_budget=remaining_budget,
                          trusted_before=sorted(trusted), candidates=eligible,
                          planned=planned, greedy_steps=steps))
    return chosen
