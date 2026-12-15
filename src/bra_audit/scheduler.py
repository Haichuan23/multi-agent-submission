"""Exact cumulative exposure and greedy marginal gains: paper Eqs. 7–13."""
import math
import random
import networkx as nx


def context(graph: nx.DiGraph, node: str, cuts: set[str]) -> set[str]:
    # The endpoint stays unchecked; upstream cut outputs are trusted boundaries.
    found = {node}
    stack = list(graph.predecessors(node))
    while stack:
        u = stack.pop()
        if u in cuts or u in found:
            continue
        found.add(u)
        stack.extend(graph.predecessors(u))
    return found


def weights(graph, round_index, last_audit):
    return {u: (round_index - last_audit.get(graph.nodes[u]['agent'], 0))
            * (1 + len(nx.descendants(graph, u))) for u in graph}


def exposure(graph, cuts, node_weights):
    return sum(sum(node_weights[u] for u in context(graph, v, cuts)) for v in graph)


def certified_region(graph, audit_points, trusted=()):
    """Projected whole-region certificates, conditional on every audit passing.

    Planning projections never grant runtime trust. Existing certificates stop
    backward traversal; a selected audit certifies only its inspected ancestors.
    """
    certified = set(trusted)
    for node in nx.topological_sort(graph):
        if node in audit_points:
            certified.update(context(graph, node, certified))
    return certified


def reuse_exposure(graph, audit_points, node_weights, trusted=()):
    # Certificates take effect AFTER their audit, never retroactively. The node
    # IDs in the unrolled execution graph sort by round, then agent, matching
    # actual execution. Include the audit endpoint's own inspection cost.
    certified = set(trusted)
    total = 0
    for node in nx.lexicographical_topological_sort(graph):
        if node in certified:
            continue
        region = context(graph, node, certified)
        total += sum(node_weights[u] for u in region)
        if node in audit_points:
            certified.update(region)
    return total


def select(graph, candidates, ratio, round_index, last_audit, strategy='bra',
           mandatory=None, rng=None, trusted=()):
    if not 0 <= ratio <= 1:
        raise ValueError('audit ratio must be between zero and one')
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError('execution graph must be a DAG')
    candidates = sorted(set(candidates))
    if not set(candidates) <= set(graph):
        raise ValueError('unknown audit candidate')
    budget = math.ceil(ratio * len(candidates))
    if mandatory is not None and (mandatory not in candidates or budget == 0):
        raise ValueError('mandatory final audit must fit inside the budget')
    chosen = {mandatory} if mandatory is not None else set()
    if strategy == 'random':
        chosen.update((rng or random.Random(0)).sample(
            [v for v in candidates if v not in chosen], budget - len(chosen)))
    elif strategy in ('bra', 'bra_reuse'):
        w = weights(graph, round_index, last_audit)
        objective = (lambda points: exposure(graph, points, w)) if strategy == 'bra' else (
            lambda points: reuse_exposure(graph, points, w, trusted))
        while len(chosen) < budget:
            old = objective(chosen)
            # Sorted iteration gives reproducible ties; recompute after every placement.
            gains = [(old - objective(chosen | {v}), v)
                     for v in candidates if v not in chosen]
            best = max(g for g, _ in gains)
            chosen.add(next(v for g, v in gains if g == best))
    else:
        raise ValueError(f'unknown scheduler: {strategy}')
    return chosen


# ---- Extension: auditor tiers with imperfect detection and per-token prices. ----

def expected_exposure(graph, miss, node_weights, order=None):
    """Eq. 9 with imperfect audit points.

    miss[s] = 1 - recall of the tier auditing s (unaudited nodes pass freely). u reaches v
    with the best-path survival max_p prod_{s in p, s != v} miss[s]; with miss == 0 for every
    audit point this is exactly the 0/1 membership of Eq. 8, so J reduces to exposure().
    """
    order = order or list(nx.topological_sort(graph))
    total = 0.0
    for v in graph:
        ancestors = nx.ancestors(graph, v)
        surv = {v: 1.0}
        for u in reversed(order):
            if u in ancestors:
                surv[u] = miss.get(u, 1.0) * max(surv[w] for w in graph.successors(u) if w in surv)
        total += sum(node_weights[u] * s for u, s in surv.items())
    return total


def select_tiered(graph, candidates, ratio, round_index, last_audit, tiers, budget_tier,
                  mandatory=None, final_tier=None):
    """Greedy (node, tier) placement under a price budget.

    tiers: {name: {'recall': q, 'cost': per-call price}}. The round may spend what
    ceil(ratio * |Q|) audits at budget_tier would cost. The mandatory final audit uses
    final_tier (default budget_tier). Each step takes the affordable addition or tier upgrade
    with the largest expected-exposure reduction per unit price, recomputed after every step.
    """
    if not 0 <= ratio <= 1:
        raise ValueError('audit ratio must be between zero and one')
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError('execution graph must be a DAG')
    candidates = sorted(set(candidates))
    if not set(candidates) <= set(graph):
        raise ValueError('unknown audit candidate')
    if any(not 0 <= t['recall'] <= 1 or t['cost'] <= 0 for t in tiers.values()):
        raise ValueError('tier recall must lie in [0, 1] and cost must be positive')
    budget = math.ceil(ratio * len(candidates)) * tiers[budget_tier]['cost']
    final_tier = final_tier or budget_tier
    plan = {}
    if mandatory is not None:
        if mandatory not in candidates or budget < tiers[final_tier]['cost']:
            raise ValueError('mandatory final audit must fit inside the budget')
        plan[mandatory] = final_tier
    spent = sum(tiers[t]['cost'] for t in plan.values())
    w = weights(graph, round_index, last_audit)
    order = list(nx.topological_sort(graph))
    names = sorted(tiers, key=lambda t: (tiers[t]['cost'], t))
    eps = 1e-9

    def value(p):
        return expected_exposure(graph, {v: 1 - tiers[t]['recall'] for v, t in p.items()}, w, order)

    while True:
        current = value(plan)
        best = None
        for v in candidates:
            old = plan.get(v)
            for t in names:
                if old is not None and tiers[t]['recall'] <= tiers[old]['recall']:
                    continue
                extra = tiers[t]['cost'] - (tiers[old]['cost'] if old else 0)
                if spent + extra > budget + eps:
                    continue
                gain = current - value({**plan, v: t})
                if old is not None and gain <= eps:
                    continue  # an upgrade must buy something; additions fill the budget as in Eq. 13
                # Ties: larger absolute gain, then cheaper tier, then lexical node order.
                key = (gain / extra if extra > eps else math.inf, gain, -tiers[t]['cost'])
                if best is None or key > best[0]:
                    best = (key, v, t, extra)
        if best is None:
            return plan
        _, v, t, extra = best
        plan[v] = t
        spent += extra
