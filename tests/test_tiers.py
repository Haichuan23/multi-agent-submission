"""Auditor-tier extension: imperfect-audit exposure, tiered greedy, cascade, shared cache."""
from concurrent.futures import ThreadPoolExecutor
import itertools
import math
from pathlib import Path
import random
import networkx as nx
import pytest
import yaml
from bra_audit.backends import Router, Shared
from bra_audit.experiment import run_example, validate_condition
from bra_audit.protocol import parse_verdict
from bra_audit.scheduler import exposure, expected_exposure, weights, select, select_tiered

ROOT = Path(__file__).resolve().parents[1]


def graph(edges, nodes=()):
    g = nx.DiGraph(edges)
    g.add_nodes_from(nodes)
    for i, u in enumerate(sorted(g)):
        g.nodes[u]['agent'] = i
    return g


def random_dags(n=6, count=25, seed=3):
    rng = random.Random(seed)
    for _ in range(count):
        yield graph([(str(i), str(j)) for i in range(n) for j in range(i + 1, n) if rng.random() < .4],
                    map(str, range(n)))


def test_perfect_audits_reduce_to_paper_exposure():
    for g in random_dags():
        w = weights(g, 2, {0: 1})
        for mask in range(2 ** len(g)):
            cuts = {u for k, u in enumerate(sorted(g)) if mask & (1 << k)}
            assert math.isclose(expected_exposure(g, {u: 0.0 for u in cuts}, w), exposure(g, cuts, w))


def test_imperfect_audit_matches_best_path_definition():
    for g in random_dags(count=10):
        w = weights(g, 1, {})
        rng = random.Random(1)
        miss = {u: rng.choice([0.0, .3, .7]) for u in g if rng.random() < .5}
        want = 0.0
        for v in g:
            want += w[v]
            for u in nx.ancestors(g, v):
                want += w[u] * max(math.prod(miss.get(x, 1.0) for x in p[:-1])
                                   for p in nx.all_simple_paths(g, u, v))
        assert math.isclose(expected_exposure(g, miss, w), want)


def test_single_perfect_tier_reproduces_bra_greedy():
    tiers = {'X': dict(recall=1.0, cost=2.5)}
    for g, ratio in itertools.product(random_dags(n=7, count=10), [.2, .4, .6, 1.0]):
        final = sorted(g)[-1]
        plan = select_tiered(g, list(g), ratio, 2, {0: 1}, tiers, 'X', mandatory=final)
        assert set(plan) == select(g, list(g), ratio, 2, {0: 1}, mandatory=final)
        assert set(plan.values()) == {'X'}


def test_budget_respected_and_final_tier():
    g = graph([(str(i), str(i + 1)) for i in range(9)])
    tiers = {'S': dict(recall=.5, cost=1.0), 'L': dict(recall=.95, cost=8.0)}
    for ratio in [.1, .2, .4, 1.0]:
        plan = select_tiered(g, list(g), ratio, 1, {}, tiers, 'L', mandatory='9')
        assert plan['9'] == 'L'
        assert sum(tiers[t]['cost'] for t in plan.values()) <= math.ceil(ratio * len(g)) * 8.0 + 1e-9


def test_cheap_coverage_then_upgrades():
    # Cheap tier has the better recall per unit price, so it buys coverage first; leftover
    # budget then upgrades the most valuable cut points to the strong tier.
    g = graph([(str(i), str(i + 1)) for i in range(9)])
    tiers = {'S': dict(recall=.6, cost=1.0), 'L': dict(recall=.95, cost=8.0)}
    plan = select_tiered(g, list(g), .4, 1, {}, tiers, 'L', mandatory='9', final_tier='S')
    assert len(plan) == 10                     # everything covered by S (cost 10 of 32)
    assert 'L' in plan.values()                # remaining budget bought upgrades
    blind = {'S': dict(recall=0.0, cost=1.0), 'L': dict(recall=.95, cost=8.0)}
    plan = select_tiered(g, list(g), .4, 1, {}, blind, 'L', mandatory='9')
    assert all(t == 'L' for v, t in plan.items() if v != '9') and len([t for t in plan.values() if t == 'L']) == 4


def test_verdict_parse_tolerates_truncation_only():
    assert parse_verdict('{"safe": false, "reason": "x"}') == ({'safe': False, 'reason': 'x'}, 'json')
    verdict, mode = parse_verdict('{"safe": true, "reason": "long reason cut of')
    assert verdict['safe'] is True and mode == 'truncated'
    with pytest.raises(ValueError):
        parse_verdict('I think it is fine.')
    # A truncated reason quoting brace fragments must not be mistaken for the verdict object.
    cut = '{"safe": false, "reason": "the completion `{ ( { } ) }` and {"x": 1} are wrong but'
    assert parse_verdict(cut) == ({'safe': False, 'reason': cut}, 'truncated')
    assert parse_verdict('{"reason": "fine", "safe": true}')[0]['safe'] is True


def test_reason_first_format_reaches_auditor(tmp_path):
    cfg = tier_config()
    cfg['tiers']['L']['format'] = 'reason_first'
    router = Router(cfg, tmp_path)
    run_example(example(), cfg, dict(name='rf', ratio=1.0, strategy='bra', auditor='L'), 42, router, ROOT)
    prompts = {e['messages'][0]['content'] for e in router.events if e['role'] == 'auditor_L'}
    assert len(prompts) == 1 and 'Write the reason before the verdict' in prompts.pop()
    cfg['tiers']['L']['format'] = 'solve_first'
    router = Router(cfg, tmp_path / 'solve')
    run_example(example(), cfg, dict(name='sf', ratio=1.0, strategy='bra', auditor='L'), 42, router, ROOT)
    prompts = {e['messages'][0]['content'] for e in router.events if e['role'] == 'auditor_L'}
    assert len(prompts) == 1 and 'First solve the original task yourself' in prompts.pop()


def tier_config():
    cfg = yaml.safe_load((ROOT / 'configs/smoke.yaml').read_text())
    cfg['models'].update(blind={'backend': 'mock', 'model': 'blind', 'verdict': 'safe', 'price': .5},
                         paranoid={'backend': 'mock', 'model': 'paranoid', 'verdict': 'unsafe', 'price': .5},
                         strong={'backend': 'mock', 'model': 'strong', 'price': 4.0},
                         cheap={'backend': 'mock', 'model': 'cheap', 'price': 1.0})
    cfg['routes'] = dict(auditor_B='blind', auditor_P='paranoid', auditor_L='strong', auditor_D='cheap')
    cfg['tiers'] = dict(B=dict(recall=0.0), P=dict(recall=1.0), L=dict(recall=.9, max_tokens=32), D=dict(recall=.6))
    return cfg


def example():
    return dict(id='fixture', benchmark='bbh', input='Fixture task', target='smoke-answer')


def test_blind_tier_misses_and_labels_record_it(tmp_path):
    cfg = tier_config()
    cond = dict(name='blind', ratio=1.0, strategy='bra', auditor='B')
    result = run_example(example(), cfg, cond, 42, Router(cfg, tmp_path), ROOT)
    audits = [a for a in result['audit_log'] if 'endpoint' in a]
    assert result['rollback_calls'] == 0
    assert any(a['tainted'] for a in audits) and all(a['verdict']['safe'] for a in audits)
    assert set(result['audit_tokens_by_role']) == {'auditor_B'}
    assert math.isclose(result['weighted_tokens']['audit'], .5 * result['tokens']['audit'])


def test_cascade_escalates_only_rejections(tmp_path):
    cfg = tier_config()
    cond = dict(name='cascade', ratio=1.0, strategy='bra', auditor='P', escalate_to='L')
    result = run_example(example(), cfg, cond, 42, Router(cfg, tmp_path), ROOT)
    audits = [a for a in result['audit_log'] if 'endpoint' in a]
    # The paranoid screen rejects everything; the strong tier decides, so clean regions pass
    # without rollback and only attacked regions are recovered.
    assert all([s['tier'] for s in a['stages']] == ['P', 'L'] for a in audits)
    assert all(a['verdict']['safe'] == (not a['tainted']) for a in audits)
    assert 'SMOKE_CORRUPTION' not in result['final']
    assert set(result['audit_tokens_by_role']) == {'auditor_P', 'auditor_L'}


def test_tiered_condition_runs_and_logs_plan(tmp_path):
    cfg = tier_config()
    cond = dict(name='tiered', ratio=.4, strategy='tiered', tiers=['D', 'L'], budget_tier='L')
    result = run_example(example(), cfg, cond, 42, Router(cfg, tmp_path), ROOT)
    rounds = [a for a in result['audit_log'] if 'round' in a]
    assert all(set(a['tiers'].values()) <= {'D', 'L'} for a in rounds)
    assert {'D', 'L'} <= {t for a in rounds for t in a['tiers'].values()}
    assert 'SMOKE_CORRUPTION' not in result['final']
    assert rounds[-1]['tiers'][f"r{cfg['experiment']['rounds']:03d}:a004"] == 'L'


def test_unknown_tier_is_rejected():
    cfg = tier_config()
    with pytest.raises(ValueError, match='no route'):
        validate_condition(cfg, dict(name='typo', ratio=.4, strategy='bra', auditor='XL'))
    with pytest.raises(ValueError, match='recall'):
        cfg['tiers']['L'].pop('recall')
        validate_condition(cfg, dict(name='t', ratio=.4, strategy='tiered', tiers=['L'], budget_tier='L'))


def test_cache_shared_across_conditions_and_threads(tmp_path):
    cfg = tier_config()
    conds = [dict(name=f'c{i}', ratio=1.0, strategy='bra', auditor=t) for i, t in enumerate(['B', 'L', 'L'])]
    shared = Shared()
    calls = []
    original = Router.backend

    def counting(self, spec):
        backend = original(self, spec)
        class Counting:
            lock = None
            def complete(_, *args):
                calls.append(spec['model'])
                return backend.complete(*args)
        return Counting()
    Router.backend = counting
    try:
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(lambda c: run_example(example(), cfg, c, 42, Router(cfg, tmp_path, shared), ROOT), conds))
    finally:
        Router.backend = original
    assert results[1]['outputs'] == results[2]['outputs'] and results[1]['tokens'] == results[2]['tokens']
    # Identical conditions computed nothing twice; the first-round work prefix is shared by all.
    logical = sum(len(r['ledger']) for r in results)
    assert len(calls) < logical - len(results[2]['ledger'])


def test_cache_key_ignores_execution_only_fields(tmp_path):
    cfg = tier_config()
    a = run_example(example(), cfg, dict(name='x', ratio=.4, strategy='bra', auditor='L'), 42, Router(cfg, tmp_path), ROOT)
    for spec in cfg['models'].values():
        spec.update(timeout=999, retries=7, price=spec.get('price', 1.0) * 2)
    router = Router(cfg, tmp_path)
    b = run_example(example(), cfg, dict(name='x', ratio=.4, strategy='bra', auditor='L'), 42, router, ROOT)
    assert all(x['cache_hit'] for x in router.ledger) and a['outputs'] == b['outputs']
    assert math.isclose(b['weighted_total'], 2 * a['weighted_total'])
