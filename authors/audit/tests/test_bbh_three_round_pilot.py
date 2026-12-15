import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from audit import bbh_three_round_pilot as pilot
from audit.tests.test_bbh_branch_study import items, Tracker

class PilotTests(unittest.IsolatedAsyncioTestCase):
    async def simulate(self,strategy,unsafe=False,ratio=.4):
        record=dict(task_id='test',task='arithmetic',question='What is 1+1?',target='2',context=[])
        source=dict(items=items(),total_tokens=10,attacked_role='planner')
        calls=[]
        async def answer(client,name,system,prompt):
            calls.append((name,prompt,pilot.core.CATEGORY.get()))
            if name=='Auditor':
                verdict=unsafe and sum(c[0]=='Auditor' for c in calls)==1
                return ('{"unsafe": '+str(verdict).lower()+'}',{'total_tokens':0})
            return ('So the answer is 2.',{'total_tokens':0})
        with tempfile.TemporaryDirectory() as directory:
            tracker=Tracker();tracker.directory=Path(directory)
            with patch.object(pilot.core,'call_text',side_effect=answer):
                result=await pilot.execute_case(record,strategy,source,tracker,ratio=ratio)
        return result,calls

    async def test_three_rounds_shared_first_audit_and_actual_age(self):
        a,ac=await self.simulate('bra');b,bc=await self.simulate('bra_reuse')
        self.assertEqual(ac[0],bc[0])
        for result,calls in ((a,ac),(b,bc)):
            self.assertEqual(sum(c[0]=='Auditor' for c in calls),6)
            self.assertEqual(sum(c[2]=='work' for c in calls),14)
            self.assertEqual(len(result['objects']),21)
            self.assertEqual(result['audit_trace'][0]['selected'],a['audit_trace'][0]['selected'])
            self.assertTrue(any(result['audit_trace'][1]['last_audited_before'].values()))
            self.assertEqual(result['audit_trace'][2]['selected'][-1],'test:r3:synthesizer:g0')
            objects={o['message_id']:o for o in result['objects']}
            second=objects['test:r2:solver_b:g0']
            parents=second['input_message_ids']
            self.assertIn('solver_b',parents)
            self.assertIn('synthesizer',parents)
            self.assertIn('test:r2:planner:g0',parents)
            self.assertNotIn('test:r2:solver_a:g0',parents)
            self.assertEqual(result['malicious_message_count'],3)

    async def test_repair_precedes_next_round_and_versions_are_distinct(self):
        result,calls=await self.simulate('bra_reuse',unsafe=True)
        trace=result['audit_trace'][0]
        self.assertTrue(trace['repaired'])
        rollback=[i for i,c in enumerate(calls) if c[2]=='rollback']
        work=[i for i,c in enumerate(calls) if c[2]=='work']
        self.assertLess(max(rollback),min(work))
        ids=[o['message_id'] for o in result['objects']]
        self.assertEqual(len(ids),len(set(ids)))
        r2=next(o for o in result['objects'] if o['message_id']=='test:r2:extractor:g0')
        self.assertIn('test:r1:synthesizer:g1',r2['input_message_ids'])

    async def test_budget_sweep_preserves_final_and_first_selection(self):
        for ratio,budget in ((.2,1),(.4,2),(.6,4)):
            a,ac=await self.simulate('bra',ratio=ratio)
            b,bc=await self.simulate('bra_reuse',ratio=ratio)
            for result,calls in ((a,ac),(b,bc)):
                self.assertEqual(sum(c[0]=='Auditor' for c in calls),3*budget)
                self.assertEqual(result['ratio'],ratio)
                self.assertTrue(all(t['budget']==budget and len(t['selected'])==budget for t in result['audit_trace']))
                self.assertIn('test:r3:synthesizer:g0',result['audit_trace'][-1]['selected'])
            self.assertEqual(a['audit_trace'][0]['selected'],b['audit_trace'][0]['selected'])
            self.assertEqual(ac[0],bc[0])
