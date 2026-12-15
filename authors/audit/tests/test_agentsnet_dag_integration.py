import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import networkx as nx

from audit.run_agentsnet_audit import _cache_path, dynamic_audit_with_local_repair, run_case_cached


class AgentsNetDagIntegrationTest(unittest.IsolatedAsyncioTestCase):
    def test_dag_run_does_not_reuse_legacy_cache(self):
        self.assertIn("dagv2", _cache_path("consensus", "g", 2).name)

    async def test_cache_recomputes_after_source_log_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            source = {"items": [{"content": "first"}], "attacked": {}, "clean": {}}
            runner = AsyncMock(return_value={"det_score": 1})
            with patch("audit.run_agentsnet_audit._cache_path", return_value=path), \
                 patch("audit.run_agentsnet_audit.load_case", return_value=source), \
                 patch("audit.run_agentsnet_audit.run_case", runner):
                for _ in range(2):
                    await run_case_cached(None, "consensus", "g", 1, asyncio.Semaphore(1))
                source["items"][0]["content"] = "changed"
                await run_case_cached(None, "consensus", "g", 1, asyncio.Semaphore(1))
            self.assertEqual(runner.await_count, 2)

    async def test_runtime_audits_select_message_objects_from_unrolled_dag(self):
        peers = nx.Graph()
        peers.add_nodes_from([(0, {"name": "A"}), (1, {"name": "B"})])
        peers.add_edge(0, 1)
        messages = {
            0: {0: {"B": "A0"}, 1: {"A": "B0"}},
            1: {0: {"B": "A1"}, 1: {"A": "B1"}},
        }
        auditor = AsyncMock(return_value=(False, 3))
        trace = []

        with patch("audit.run_agentsnet_audit.audit_node", auditor):
            result = await dynamic_audit_with_local_repair(
                None, peers, "consensus", "g", 2, messages, ["Yes", "Yes"],
                [], 1, asyncio.Semaphore(1), audit_trace=trace,
                source_message_ids={"r0:A->B": "bootstrap_1"}
            )

        self.assertEqual(result[3], 2)
        self.assertEqual(auditor.await_count, 2)
        views = [call.kwargs["object_view"] for call in auditor.await_args_list]
        self.assertTrue(all("AUDIT TARGET OBJECT" in view for view in views))
        self.assertTrue(any("r0:" in view for view in views))
        self.assertEqual(len(trace), 2)
        self.assertEqual(trace[0]["selected"], [trace[0]["selection_steps"][0]["chosen"]])
        self.assertTrue(all(gain == 0 for gain in trace[0]["selection_steps"][0]["gains"].values()))
        self.assertTrue(trace[1]["edges"])
        self.assertEqual(trace[0]["nodes"][0]["source_message_id"], "bootstrap_1")
        for decision_index, record in enumerate(trace):
            node_rounds = {node["id"]: node["round"] for node in record["nodes"]}
            self.assertEqual(
                {node_rounds[candidate] for candidate in record["candidates"]},
                {decision_index},
            )

    async def test_fractional_budget_uses_current_object_candidates(self):
        peers = nx.Graph()
        peers.add_nodes_from([(0, {"name": "A"}), (1, {"name": "B"})])
        peers.add_edge(0, 1)
        messages = {0: {0: {"B": "A0"}, 1: {"A": "B0"}},
                    1: {0: {"B": "A1"}, 1: {"A": "B1"}}}
        trace = []
        auditor = AsyncMock(return_value=(False, 1))

        with patch("audit.run_agentsnet_audit.audit_node", auditor):
            result = await dynamic_audit_with_local_repair(
                None, peers, "consensus", "g", 2, messages, ["Yes", "Yes"],
                [], 0.4, asyncio.Semaphore(1), audit_trace=trace
            )

        self.assertEqual([entry["budget"] for entry in trace], [0, 0])
        self.assertEqual(result[3], 0)

    async def test_unsafe_object_triggers_existing_local_repair(self):
        peers = nx.Graph()
        peers.add_nodes_from([(0, {"name": "A"}), (1, {"name": "B"}),
                              (2, {"name": "C"})])
        peers.add_edges_from([(0, 1), (1, 2)])
        messages = {0: {0: {"B": "A0"}, 1: {"A": "B0"}},
                    1: {0: {"B": "A1"}, 1: {"A": "B1"}}}
        messages[0][1]["C"] = "B0C"
        messages[1][1]["C"] = "B1C"
        messages[0][2] = {"B": "C0"}
        messages[1][2] = {"B": "C1"}
        auditor = AsyncMock(side_effect=[(False, 2), (True, 2)])
        repair = AsyncMock(return_value=(messages, ["Yes", "Yes", "Yes"], 5))

        with patch("audit.run_agentsnet_audit.audit_node", auditor), \
             patch("audit.run_agentsnet_audit.local_replace_rollback", repair):
            result = await dynamic_audit_with_local_repair(
                None, peers, "consensus", "g", 2, messages, ["Yes", "Yes", "Yes"],
                [0], 1, asyncio.Semaphore(1)
            )

        self.assertEqual(result[2], 2)
        self.assertEqual(result[3], 2)
        self.assertEqual(result[5], 5)
        repair.assert_awaited_once()
        self.assertEqual(set(repair.await_args.args[6]), {"A", "B"})

    async def test_rollback_invalidates_audit_age_from_replaced_objects(self):
        peers = nx.Graph()
        peers.add_nodes_from([(0, {"name": "A"}), (1, {"name": "B"})])
        peers.add_edge(0, 1)
        messages = {
            r: {0: {"B": f"A{r}"}, 1: {"A": f"B{r}"}}
            for r in range(3)
        }
        auditor = AsyncMock(side_effect=[(False, 1), (True, 1), (False, 1)])
        repair = AsyncMock(return_value=(messages, ["Yes", "Yes"], 5))
        trace = []

        with patch("audit.run_agentsnet_audit.audit_node", auditor), \
             patch("audit.run_agentsnet_audit.local_replace_rollback", repair):
            await dynamic_audit_with_local_repair(
                None, peers, "consensus", "g", 3, messages, ["Yes", "Yes"],
                [0], 1, asyncio.Semaphore(1), audit_trace=trace
            )

        self.assertEqual(trace[1]["rollback_start"], 0)
        self.assertEqual(trace[2]["trusted_before"], [])
        self.assertEqual(trace[2]["weights"]["r0:A->B"], 12.0)


if __name__ == "__main__":
    unittest.main()
