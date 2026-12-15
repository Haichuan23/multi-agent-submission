"""Subsequent scheduler invocations can use real certificates; no extra invocation is assumed."""
import unittest
import networkx as nx
from audit.runtime_dag import audit_context, exposure_weights, next_audit_point, select_points


class SelectionCertificateTests(unittest.TestCase):
    def setUp(self):
        self.graph = nx.DiGraph()
        for i in range(7):
            self.graph.add_node(str(i),agent=str(i),round=i)
        self.graph.add_edges_from([('0','6'),('1','2'),('1','4'),('2','3'),('2','4'),
                                   ('2','5'),('2','6'),('3','4'),('4','5'),('4','6')])
        self.weights = exposure_weights(self.graph,decision_round=8,
            last_audited_round={'0':1,'1':5,'2':4,'3':1,'4':6,'5':1,'6':3})

    def next_point(self,strategy,trusted=(),after=None,budget=3,trace=None):
        return next_audit_point(self.graph,candidates=list(self.graph),remaining_budget=budget,
            weights=self.weights,mandatory=['6'],trusted=trusted,after=after,strategy=strategy,trace=trace)

    def test_first_choice_and_greedy_scores_identical_without_certificates(self):
        traces = {}
        for strategy in ('bra','bra_reuse'):
            traces[strategy] = []
            self.assertEqual(self.next_point(strategy,trace=traces[strategy]),'2')
        self.assertEqual(traces['bra'],traces['bra_reuse'])
        self.assertEqual(traces['bra'][0]['trusted_before'],[])

    def test_same_actual_trust_always_uses_same_bra_formula(self):
        for trusted in (set(),{'1'},{'1','2'}):
            candidates=[node for node in self.graph if node not in trusted]
            results=[]
            for strategy in ('bra','bra_reuse'):
                trace=[]
                points=select_points(self.graph,candidates=candidates,budget=3,
                    weights=self.weights,mandatory=['6'],trusted=trusted,strategy=strategy,trace=trace)
                results.append((points,trace))
            self.assertEqual(results[0],results[1])

    def test_later_choice_can_change_only_after_different_real_certification(self):
        first=self.next_point('bra')
        self.assertEqual(first,self.next_point('bra_reuse'))
        inspected=audit_context(self.graph,first,set())
        self.assertEqual(inspected,{'1','2'})
        self.assertEqual(self.next_point('bra',trusted={first},after=first,budget=2),'4')
        self.assertEqual(self.next_point('bra_reuse',trusted=inspected,after=first,budget=2),'3')

    def test_rejection_changes_no_certificates_and_keeps_next_choice_identical(self):
        first=self.next_point('bra')
        self.assertEqual(self.next_point('bra',after=first,budget=2),
                         self.next_point('bra_reuse',after=first,budget=2))

    def test_final_check_is_reserved_when_one_slot_remains(self):
        for strategy in ('bra','bra_reuse'):
            self.assertEqual(self.next_point(strategy,budget=1),'6')


if __name__=='__main__':
    unittest.main()
