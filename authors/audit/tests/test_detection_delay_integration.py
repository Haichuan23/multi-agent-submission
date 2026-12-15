import asyncio
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import networkx as nx

from audit import run_agentsnet_audit as agentsnet
from audit import run_audit_BBH_and_research as pipeline


class DelayCacheIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_agentsnet_upgrades_old_cache_without_model_calls(self):
        source = {"items": [], "attacked": {"rounds": 2}, "clean": {}}
        trace = [{"decision_round": 1,
                  "nodes": [{"id": "m", "agent": "A", "round": 0},
                            {"id": "b", "agent": "B", "round": 0},
                            {"id": "c", "agent": "C", "round": 0}],
                  "edges": [["m", "b"], ["b", "c"]], "regions": {}, "verdicts": {}}]
        graph = nx.Graph()
        graph.add_node(0, name="A")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"cache.json"
            path.write_text(json.dumps({"source_digest": hashlib.sha256(
                json.dumps(source, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                "audit_trace": trace, "delay_metrics_version": 1, "gw_add": 4}))
            runner = AsyncMock(side_effect=AssertionError("must not call models"))
            with patch.object(agentsnet, "load_case", return_value=source), \
                 patch.object(agentsnet, "_cache_path", return_value=path), \
                 patch.object(agentsnet, "build_graph", return_value=graph), \
                 patch.object(agentsnet, "malicious_ids", return_value=[0]), \
                 patch.object(agentsnet, "run_case", runner):
                result = await agentsnet.run_case_cached(None, "consensus", "g", 1, asyncio.Semaphore(1))
            self.assertEqual(result["add"], 2)
            self.assertEqual(result["gw_add"], 6)
            self.assertEqual(result["delay_metrics_version"], 2)
            self.assertEqual(result["undetected_message_count"], 1)
            self.assertEqual(json.loads(path.read_text())["add"], 2)
            runner.assert_not_awaited()

    async def test_pipeline_upgrades_old_cache_without_model_calls(self):
        source = {"items": [
            {"message_id": "m", "round": 0, "sender": "A", "receiver": "B", "is_malicious": True},
            {"message_id": "h", "round": 1, "sender": "B", "receiver": "Final"}],
            "attacked": {}, "clean": {}}
        trace = [{"regions": {"h": ["m", "h"]}, "verdicts": {"h": {"unsafe": True}}}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"cache.json"
            path.write_text(json.dumps({"source_digest": hashlib.sha256(
                json.dumps(source, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                "audit_trace": trace, "delay_metrics_version": 1, "gw_add": -1}))
            runner = AsyncMock(side_effect=AssertionError("must not call models"))
            with patch.object(pipeline, "load_case", return_value=source), \
                 patch.object(pipeline, "_cache_path", return_value=path), \
                 patch.object(pipeline, "run_case", runner):
                result = await pipeline.run_case_cached(None, "bbh", "task", 1)
            self.assertEqual(result["add"], 2)
            self.assertEqual(result["region_add"], 1)
            self.assertEqual(result["gw_add"], 3)
            self.assertEqual(result["delay_metrics_version"], 2)
            self.assertEqual(json.loads(path.read_text())["region_add"], 1)
            runner.assert_not_awaited()
