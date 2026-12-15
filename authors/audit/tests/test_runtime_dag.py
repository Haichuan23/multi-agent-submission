import unittest

import networkx as nx

from audit.runtime_dag import (
    audit_context,
    budget_from_ratio,
    build_agentsnet_dag,
    build_agentsnet_dag_from_transcript,
    build_pipeline_dag,
    cumulative_exposure,
    exposure_weights,
    format_audit_region,
    marginal_gain,
    select_points,
)


class RuntimeDagTest(unittest.TestCase):
    def test_chain_gains_match_paper_example(self):
        graph = nx.DiGraph()
        graph.add_nodes_from((name, {"agent": name, "round": 0}) for name in "abcde")
        graph.add_edges_from(zip("abcd", "bcde"))
        weights = {name: 1.0 for name in graph}

        self.assertEqual(
            [marginal_gain(graph, weights, set(), name) for name in "abcde"],
            [4.0, 6.0, 6.0, 4.0, 0.0],
        )
        self.assertEqual(cumulative_exposure(graph, weights, {"c"}), 9.0)

    def test_dag_context_preserves_branch_that_bypasses_checkpoint(self):
        graph = nx.DiGraph()
        graph.add_nodes_from((name, {"agent": name, "round": 0}) for name in "abcd")
        graph.add_edges_from([("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")])

        self.assertEqual(audit_context(graph, "d", {"b"}), {"a", "c", "d"})
        self.assertEqual(audit_context(graph, "d", {"b", "c"}), {"d"})

    def test_formatted_region_identifies_one_target_message(self):
        graph = nx.DiGraph()
        graph.add_node("m1", agent="A", receiver="B", round=0, content="first", kind="neighbor_message")
        graph.add_node("m2", agent="B", receiver="C", round=1, content="second", kind="neighbor_message")
        graph.add_edge("m1", "m2")

        view = format_audit_region(graph, "m2", selected={"m2"})

        self.assertIn("AUDIT TARGET OBJECT m2", view)
        self.assertIn("m1", view)
        self.assertIn("first", view)
        self.assertIn("second", view)

    def test_pipeline_uses_only_previous_round_deliveries(self):
        items = [
            {"message_id": "m1", "sender": "Planner", "receiver": "Researcher_1", "round": 0, "content": "a"},
            {"message_id": "m2", "sender": "Planner", "receiver": "Researcher_2", "round": 0, "content": "b"},
            {"message_id": "m3", "sender": "Researcher_1", "receiver": "Critic", "round": 1, "content": "c"},
            {"message_id": "m4", "sender": "Critic", "receiver": "Final", "round": 2, "content": "d"},
        ]

        graph = build_pipeline_dag(items)

        self.assertEqual(set(graph), {"m1", "m2", "m3", "m4"})
        self.assertEqual(set(graph.edges), {("m1", "m3"), ("m3", "m4")})
        self.assertEqual(graph.nodes["m2"]["agent"], "Planner")

    def test_agentsnet_messages_are_independent_nodes_with_causal_edges(self):
        items = [
            {"message_id": "a-b-0", "sender": "A", "receiver": "B", "round": 0,
             "message_type": "neighbor_message", "content": "first"},
            {"message_id": "a-c-0", "sender": "A", "receiver": "C", "round": 0,
             "message_type": "neighbor_message", "content": "second"},
            {"message_id": "b-c-1", "sender": "B", "receiver": "C", "round": 1,
             "message_type": "neighbor_message", "content": "third",
             "input_message_ids": ["a-b-0"]},
        ]

        graph = build_agentsnet_dag(items)

        self.assertEqual(set(graph), {"a-b-0", "a-c-0", "b-c-1"})
        self.assertEqual(set(graph.edges), {("a-b-0", "b-c-1")})
        self.assertEqual(graph.nodes["a-b-0"]["content"], "first")

    def test_agentsnet_transcript_uses_only_previous_round_deliveries(self):
        peers = nx.Graph()
        peers.add_nodes_from([(0, {"name": "A"}), (1, {"name": "B"}), (2, {"name": "C"})])
        peers.add_edges_from([(0, 1), (1, 2)])
        transcript = {
            0: {0: {"B": "a to b"}, 1: {"A": "b to a", "C": "b to c"},
                2: {"B": "c to b"}},
            1: {1: {"C": "later"}},
        }

        graph = build_agentsnet_dag_from_transcript(peers, transcript, upto_round=1)

        self.assertEqual(graph.nodes["r1:B->C"]["content"], "later")
        self.assertIn(("r0:A->B", "r1:B->C"), graph.edges)
        self.assertNotIn(("r0:B->C", "r1:B->C"), graph.edges)
        self.assertIn(("r0:C->B", "r1:B->C"), graph.edges)
        self.assertNotIn(("r0:B->A", "r0:B->C"), graph.edges)

    def test_agentsnet_does_not_link_sender_history(self):
        peers = nx.Graph()
        peers.add_nodes_from([(0, {"name": "A"}), (1, {"name": "B"})])
        peers.add_edge(0, 1)
        transcript = {0: {0: {"B": "a0"}, 1: {"A": "b0"}},
                      1: {1: {"A": "b1"}}}

        graph = build_agentsnet_dag_from_transcript(peers, transcript, upto_round=1)

        self.assertIn(("r0:A->B", "r1:B->A"), graph.edges)
        self.assertNotIn(("r0:B->A", "r1:B->A"), graph.edges)

    def test_weights_and_budget_use_exact_dag_descendants(self):
        graph = nx.DiGraph()
        graph.add_nodes_from((name, {"agent": agent, "round": 1})
                             for name, agent in [("a", "A"), ("b", "B"), ("c", "C")])
        graph.add_edges_from([("a", "b"), ("b", "c")])

        weights = exposure_weights(graph, decision_round=1, last_audited_round={"A": 0, "B": 1, "C": 1})
        picked = select_points(graph, candidates=["a", "b", "c"], budget=1, weights=weights)

        self.assertEqual(weights, {"a": 6.0, "b": 2.0, "c": 1.0})
        self.assertEqual(picked, ["a"])

    def test_previous_trusted_point_bounds_new_selection(self):
        graph = nx.DiGraph()
        graph.add_nodes_from((name, {"agent": name, "round": 0}) for name in "abcd")
        graph.add_edges_from(zip("abc", "bcd"))
        weights = {"a": 1.0, "b": 1.0, "c": 5.0, "d": 1.0}

        picked = select_points(graph, candidates=["a", "c", "d"], budget=1,
                               weights=weights, trusted={"b"})

        self.assertEqual(picked, ["c"])

    def test_ratio_budget_counts_runtime_candidates(self):
        self.assertEqual(budget_from_ratio(0.4, 5), 2)
        self.assertEqual(budget_from_ratio(0.4, 2), 0)
        with self.assertRaises(ValueError):
            budget_from_ratio(1.2, 5)

    def test_selection_trace_records_recomputable_marginal_gains(self):
        graph = nx.DiGraph()
        graph.add_nodes_from((name, {"agent": name, "round": 0}) for name in "abcd")
        graph.add_edges_from([("a", "b"), ("b", "c"), ("c", "d")])
        trace = []

        picked = select_points(graph, candidates=list("abcd"), budget=1,
                               weights={name: 1.0 for name in graph}, trace=trace)

        self.assertEqual(picked, ["b"])
        self.assertEqual(trace[0]["objective_before"], 10.0)
        self.assertEqual(trace[0]["gains"], {"a": 3.0, "b": 4.0, "c": 3.0, "d": 0.0})
        self.assertEqual(trace[0]["chosen"], "b")


if __name__ == "__main__":
    unittest.main()
