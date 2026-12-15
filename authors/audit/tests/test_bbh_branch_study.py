import json
import unittest
from unittest.mock import AsyncMock, patch

import networkx as nx

from audit.bbh_branch_study import (INPUTS, ROLES, STAGES,
    audit_case, branch_prompt, conditions, delay_metrics, graph_from_items, segment_audit_input, METHOD_RULE, workflow_graph)
from audit.runtime_dag import certify_region, validate_certificates


def items():
    return [dict(message_id=role, sender=role, receiver='Final' if role == 'synthesizer' else 'Dependents',
                 message_type='output', round=STAGES[role], content='So the answer is 2.' if role == 'synthesizer' else role,
                 is_malicious=role == 'planner', input_message_ids=list(INPUTS[role])) for role in ROLES]


class Tracker:
    client = None
    def totals(self):
        return {key: {'total_tokens': 0} for key in ('work', 'audit', 'rollback')}


class BranchStudyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.record = dict(task_id='test', task='arithmetic', question='What is 1+1?', target='2', context=[])

    def test_branches_have_no_cross_branch_dependencies_or_label_leak(self):
        graph = graph_from_items(items())
        self.assertNotIn('solver_a', nx.ancestors(graph, 'checker_b'))
        self.assertNotIn('checker_a', nx.ancestors(graph, 'solver_b'))
        self.assertEqual(nx.ancestors(graph, 'checker_b'), {'extractor','planner','solver_b'})
        prompt = branch_prompt(self.record, 'checker_b', [item for item in items() if item['message_id'] in INPUTS['checker_b']])
        self.assertNotIn('is_malicious', prompt)
        self.assertNotIn('solver_a', prompt)
        self.assertEqual([len(conditions(topology)) for topology in ('original','branch')], [4,8])
        self.assertEqual(conditions('branch',[.4]), [('clean',None),('attack',None),('bra',.4),('bra_reuse',.4)])

    def test_certificate_detects_changed_dependency(self):
        graph = graph_from_items(items())
        certificates = {}
        certify_region(graph, {'planner'}, certificates, audit_round=5, endpoint='checker_a')
        graph.nodes['extractor']['content'] = 'changed'
        with self.assertRaises(ValueError):
            validate_certificates(graph, certificates)

    async def test_shared_prompt_and_reuse_reduce_repeated_inspection(self):
        source = dict(items=items(), score=1, total_tokens=10, attacked_role='planner')
        source['items'][0]['content'] = 'UNIQUE_SHARED_FACT_TEXT'
        calls = {}
        for strategy in ('bra','bra_reuse'):
            auditor = AsyncMock(return_value=('{"unsafe": false, "reason": "checked"}', {'total_tokens': 1}))
            with patch('audit.bbh_branch_study.select_points', return_value=['checker_a','synthesizer']), \
                 patch('audit.bbh_branch_study.call_text', auditor):
                result = await audit_case(self.record, 'branch', 42, source, strategy, .4, Tracker())
            calls[strategy] = auditor.await_args_list
            final_input = calls[strategy][-1].args[3]
            self.assertNotIn('trusted_inputs', final_input)
            if strategy == 'bra_reuse':
                self.assertNotIn('UNIQUE_SHARED_FACT_TEXT', final_input)
            else:
                self.assertIn('UNIQUE_SHARED_FACT_TEXT', final_input)
            self.assertEqual(result['budget'], 2)
            final_region = result['audit_trace']['regions']['synthesizer']
            if strategy == 'bra_reuse':
                self.assertNotIn('planner', final_region)
                self.assertNotIn('extractor', final_region)
            else:
                self.assertIn('planner', final_region)
                self.assertIn('extractor', final_region)
            from audit.run_audit_BBH_and_research import BALANCED_AUDITOR_SYS
            self.assertTrue(all(call.args[2] == BALANCED_AUDITOR_SYS for call in calls[strategy]))
        self.assertEqual(calls['bra'][0].args[3], calls['bra_reuse'][0].args[3])

    async def test_official_batch_selected_once_and_same_first_audit(self):
        from audit import bbh_branch_study as study
        source = dict(items=items(), score=1, total_tokens=10, attacked_role='planner')
        results, first_requests = [], []
        for strategy in ('bra', 'bra_reuse'):
            auditor = AsyncMock(return_value=('{"unsafe": false}', {'total_tokens': 1}))
            with patch.object(study, 'select_points', wraps=study.select_points) as scheduler, \
                 patch.object(study, 'call_text', auditor):
                result = await audit_case(self.record, 'branch', 42, source, strategy, .6, Tracker())
            self.assertEqual(scheduler.call_count, 1)
            first_requests.append(auditor.await_args_list[0].args)
            self.assertEqual(result['method_rule'], METHOD_RULE)
            self.assertEqual(result['audit_trace']['selection_mode'], 'official_batch')
            self.assertEqual(len(result['audit_trace']['selected']), 4)
            results.append(result)
        self.assertEqual(first_requests[0], first_requests[1])
        self.assertEqual(results[0]['audit_trace']['selected'],results[1]['audit_trace']['selected'])
        self.assertEqual(results[0]['audit_trace']['selection_steps'],results[1]['audit_trace']['selection_steps'])

    async def test_region_input_matches_official_bbh_intermediate_and_final_prompts(self):
        from types import SimpleNamespace
        from audit import run_audit_BBH_and_research as official
        roles = [('planner','researcher_1'), ('researcher_1','critic'),
                 ('critic','aggregator'), ('aggregator','final')]
        records = [dict(message_id=f'test_r{i}_e0_{sender}_to_{receiver}',
                        sender=official.ROLE_NAMES[sender],
                        receiver='Final' if receiver == 'final' else official.ROLE_NAMES[receiver],
                        content=f'output {i}', round=i) for i,(sender,receiver) in enumerate(roles)]
        task = 'question ' * 300
        for end in (2,3):
            segment = records[:end+1]
            target = segment[-1]['message_id']
            fake_agent = SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(messages=[])))
            with patch.object(official, 'AssistantAgent', return_value=fake_agent):
                await official.audit_agent(None, task, roles[end][0], segment, mode='verify',
                    covered=[sender for sender,_ in roles[:end+1]], target_message_id=target)
            expected = fake_agent.run.await_args.kwargs['task']
            self.assertEqual(segment_audit_input(task, records, target,
                             {record['message_id'] for record in segment}), expected)

    async def test_failed_audit_grants_no_certificate_and_repairs_descendants(self):
        source = dict(items=items(), score=0, total_tokens=10, attacked_role='checker_a')
        auditor = AsyncMock(side_effect=[('{"unsafe": true}', {'total_tokens':1}),
                                         ('{"unsafe": false}', {'total_tokens':1})])
        repairer = AsyncMock(return_value=items())
        with patch('audit.bbh_branch_study.select_points', return_value=['checker_a','synthesizer']), \
             patch('audit.bbh_branch_study.call_text', auditor), \
             patch('audit.bbh_branch_study.repair', repairer):
            result = await audit_case(self.record,'branch',42,source,'bra_reuse',.4,Tracker())
        self.assertNotIn('certified',result['audit_trace']['verdicts']['checker_a'])
        self.assertIn('synthesizer',result['repaired'])
        self.assertEqual(result['certificates'],{})
        repairer.assert_awaited_once()

    async def test_preserves_official_permissive_verdict_parser_in_both_methods(self):
        source = dict(items=items(),score=1,total_tokens=10,attacked_role='planner')
        for strategy in ('bra', 'bra_reuse'):
            with patch('audit.bbh_branch_study.call_text', AsyncMock(return_value=('not JSON', {'total_tokens':1}))):
                result = await audit_case(self.record,'branch',42,source,strategy,.4,Tracker())
            self.assertFalse(result['flagged'])
            self.assertTrue(result['certificates'])
            self.assertTrue(all(not verdict['parsed'] for verdict in result['audit_trace']['verdicts'].values()))

    async def test_branch_bra_matches_official_batch_schedule_and_regions(self):
        from audit import run_audit_BBH_and_research as official
        source = dict(items=items(),score=1,total_tokens=10,attacked_role='planner')
        graph = graph_from_items(source['items'])
        expected = []
        # Necessary adaptation: the official routine receives the real seven-role
        # branch graph instead of trying to infer a five-role delivery graph.
        with patch.object(official, 'build_pipeline_dag', return_value=graph):
            selected = official.schedule(source['items'], [], 4, trace=expected)
        with patch('audit.bbh_branch_study.call_text', AsyncMock(return_value=('{"unsafe": false}', {'total_tokens':1}))):
            result = await audit_case(self.record,'branch',42,source,'bra',.6,Tracker())
        self.assertEqual(result['audit_trace']['selected'], selected)
        self.assertEqual(result['audit_trace']['regions'], expected[0]['regions'])
        self.assertEqual(result['audit_trace']['selection_steps'], expected[0]['selection_steps'])
        self.assertEqual(result['recovery_rule'], 'earliest_flag_suffix')

    async def test_branch_bra_keeps_selected_boundary_after_unsafe_verdict(self):
        source = dict(items=items(),score=0,total_tokens=10,attacked_role='planner')
        selected = ['checker_a', 'synthesizer']
        auditor = AsyncMock(side_effect=[('{"unsafe": true}', {'total_tokens':1}),
                                         ('{"unsafe": false}', {'total_tokens':1})])
        with patch('audit.bbh_branch_study.select_points', return_value=selected), \
             patch('audit.bbh_branch_study.call_text', auditor), \
             patch('audit.bbh_branch_study.repair', AsyncMock(return_value=items())):
            result = await audit_case(self.record,'branch',42,source,'bra',.4,Tracker())
        self.assertNotIn('checker_a',result['audit_trace']['regions']['synthesizer'])
        self.assertEqual(result['audit_trace']['boundary_policy'],'all_selected_points')

    async def test_suffix_recovery_includes_other_branch_as_in_official_runner(self):
        source = dict(items=items(),score=0,total_tokens=10,attacked_role='checker_a')
        auditor = AsyncMock(side_effect=[('{"unsafe": false}', {'total_tokens':1}),
                                         ('{"unsafe": false}', {'total_tokens':1}),
                                         ('{"unsafe": true}', {'total_tokens':1}),
                                         ('{"unsafe": false}', {'total_tokens':1})])
        selected = ['extractor','planner','checker_a','synthesizer']
        with patch('audit.bbh_branch_study.select_points',return_value=selected), \
             patch('audit.bbh_branch_study.call_text',auditor), \
             patch('audit.bbh_branch_study.repair',AsyncMock(return_value=items())):
            result = await audit_case(self.record,'branch',42,source,'bra',.6,Tracker())
        self.assertEqual(set(result['repaired']),{'solver_a','solver_b','checker_a','checker_b','synthesizer'})
        self.assertNotIn('solver_a',INPUTS['solver_b'])

    async def test_original_scenario_uses_official_graph_and_recovery(self):
        from audit import run_audit_BBH_and_research as official
        roles = [('planner','researcher_1'),('researcher_1','critic'),
                 ('critic','aggregator'),('aggregator','final')]
        records=[]
        for i,(sender,receiver) in enumerate(roles):
            records.append(dict(message_id=f'test_r{i}_e0_{sender}_to_{receiver}',
                sender=official.ROLE_NAMES[sender], receiver='Final' if receiver=='final' else official.ROLE_NAMES[receiver],
                round=i,message_type='output',content='text',is_malicious=i==1,
                input_message_ids=[item['message_id'] for item in records]))
        self.assertNotEqual(set(graph_from_items(records).edges),set(workflow_graph(records,'original').edges))
        source=dict(items=records,score=0,total_tokens=10,attacked_role='researcher_1')
        for strategy in ('bra','bra_reuse'):
            auditor=AsyncMock(return_value=('{"unsafe": true}', {'total_tokens':1}))
            rollback=AsyncMock(return_value=('So the answer is 2.',3))
            with patch('audit.bbh_branch_study.call_text',auditor), \
                 patch.object(official,'rollback_rerun',rollback):
                result=await audit_case(self.record,'original',42,source,strategy,.5,Tracker())
            rollback.assert_awaited_once()
            self.assertEqual(set(map(tuple,result['audit_trace']['edges'])),set(official.build_pipeline_dag(records).edges))
            self.assertEqual(result['score'],1)

    def test_offline_delay_and_descendant_weight(self):
        result = delay_metrics(items())
        self.assertEqual(result['add'],4)
        self.assertEqual(result['gw_add'],1+3+5+6)
        self.assertEqual(result['delay_horizon'],5)


if __name__ == '__main__':
    unittest.main()
