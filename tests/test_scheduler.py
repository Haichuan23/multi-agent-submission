import itertools
import math
import random
import networkx as nx
import pytest
from bra_audit.scheduler import context, exposure, weights, select, certified_region, reuse_exposure


def graph(edges, nodes=()):
    g = nx.DiGraph(edges)
    g.add_nodes_from(nodes)
    for i, u in enumerate(g):
        g.nodes[u]['agent'] = i
    return g


def test_bypass_path_preserved():
    g = graph([('a', 'b'), ('a', 'c'), ('b', 'd'), ('c', 'd')])
    assert context(g, 'd', {'b'}) == {'a', 'c', 'd'}
    assert context(g, 'd', {'b', 'c'}) == {'d'}
    assert context(g, 'b', {'b'}) == {'a', 'b'}


def test_context_against_path_definition():
    # Exhaustive paths oracle over random small DAGs, including bypass branches.
    rng = random.Random(8)
    for _ in range(30):
        g = graph([(str(i), str(j)) for i in range(5) for j in range(i+1, 5)
                   if rng.random() < .4], map(str, range(5)))
        for mask in range(32):
            cuts = {str(i) for i in range(5) if mask & (1 << i)}
            for v in g:
                expected = {v}
                for u in g:
                    if u != v and any(not (set(p[:-1]) & cuts) for p in nx.all_simple_paths(g, u, v)):
                        expected.add(u)
                assert context(g, v, cuts) == expected


def test_weights_and_chain_exposure():
    g = graph([('a', 'b'), ('b', 'c')])
    w = weights(g, 2, {0: 1, 1: 0, 2: 1})
    assert w == {'a': 3, 'b': 4, 'c': 1}
    assert exposure(g, set(), w) == 18
    assert exposure(g, {'b'}, w) == 11


def test_greedy_recomputes_marginal_gains():
    g = graph([(str(i), str(i+1)) for i in range(7)])
    w = weights(g, 1, {})
    chosen = set()
    for _ in range(3):
        old = exposure(g, chosen, w)
        remaining = sorted(set(g) - chosen)
        best = max(old - exposure(g, chosen | {u}, w) for u in remaining)
        chosen.add(next(u for u in remaining if old - exposure(g, chosen | {u}, w) == best))
    assert select(g, list(g), 3/8, 1, {}) == chosen


@pytest.mark.parametrize('ratio', [.2, .4, .6, 1])
def test_budget_and_mandatory_final(ratio):
    g = graph([('a','b'), ('b','c'), ('c','d'), ('d','e')])
    for strategy in ['bra', 'bra_reuse', 'random']:
        result = select(g, list(g), ratio, 1, {}, strategy, mandatory='e')
        assert len(result) == math.ceil(ratio * len(g))
        assert 'e' in result


def test_invalid_graph():
    with pytest.raises(ValueError):
        select(graph([('a','b'),('b','a')]), ['a'], .4, 1, {})


def test_shared_region_certified_for_sibling_branch():
    g = graph([('a','v'), ('b','v'), ('c','v'), ('v','x'), ('v','y'), ('v','z')])
    certified = certified_region(g, {'x'})
    assert certified == {'a', 'b', 'c', 'v', 'x'}
    assert context(g, 'y', certified) == {'y'}
    assert context(g, 'y', {'x'}) == {'a', 'b', 'c', 'v', 'y'}
    assert reuse_exposure(g, {'x'}, dict.fromkeys(g, 1)) == 14


def test_reuse_does_not_certify_bypass_or_future_version():
    g = graph([('a','v'), ('v','x'), ('v','y'), ('u','y'), ('x','x_next')])
    certified = certified_region(g, {'x'})
    assert context(g, 'y', certified) == {'u', 'y'}
    assert 'x_next' not in certified
    assert context(g, 'x_next', certified) == {'x_next'}


def test_reuse_greedy_matches_independent_coverage_oracle():
    g = graph([('a','v'), ('b','v'), ('v','x'), ('v','y'), ('y','z')])
    w = weights(g, 1, {})
    trusted = {'a'}

    def oracle(points):
        covered, total = set(trusted), 0
        for v in nx.lexicographical_topological_sort(g):
            if v in covered:
                continue
            unchecked = (nx.ancestors(g, v) | {v}) - covered
            total += sum(w[u] for u in unchecked)
            if v in points:
                covered |= unchecked
        return total

    chosen = set()
    for _ in range(2):
        gains = {v: oracle(chosen)-oracle(chosen | {v}) for v in sorted(set(g)-chosen)}
        chosen.add(max(gains, key=gains.get))
    assert select(g, list(g), 2/len(g), 1, {}, 'bra_reuse', trusted=trusted) == chosen


def test_late_audit_does_not_erase_past_exposure():
    g = graph([('a','b'), ('b','c'), ('c','d')])
    w = dict.fromkeys(g, 1)
    assert reuse_exposure(g, {'d'}, w) == 10
    assert reuse_exposure(g, {'b'}, w) == 6
    assert reuse_exposure(g, {'b', 'd'}, w) == 6
