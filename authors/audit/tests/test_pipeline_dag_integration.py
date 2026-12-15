import unittest
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

from audit.run_audit_BBH_and_research import _cache_path, run_case_cached, run_object_audit_pass, schedule


def pipeline_items():
    return [
        {"message_id": "task_r0_e0_planner_to_researcher_1", "sender": "Planner",
         "receiver": "Researcher_1", "round": 0, "content": "one", "is_malicious": False},
        {"message_id": "task_r0_e1_planner_to_researcher_2", "sender": "Planner",
         "receiver": "Researcher_2", "round": 0, "content": "two", "is_malicious": False},
        {"message_id": "task_r1_e0_researcher_1_to_critic", "sender": "Researcher_1",
         "receiver": "Critic", "round": 1, "content": "three", "is_malicious": True},
        {"message_id": "task_r2_e0_aggregator_to_final", "sender": "Aggregator",
         "receiver": "Final", "round": 2, "content": "four", "is_malicious": False},
    ]


class PipelineDagIntegrationTest(unittest.IsolatedAsyncioTestCase):
    def test_dag_run_does_not_reuse_legacy_cache(self):
        self.assertIn("dagv2", _cache_path("bbh", "case", 2).name)

    async def test_cache_recomputes_after_source_log_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            source = {"items": [{"content": "first"}], "attacked": {}, "clean": {}}
            runner = AsyncMock(return_value={"det_score": 1})
            with patch("audit.run_audit_BBH_and_research._cache_path", return_value=path), \
                 patch("audit.run_audit_BBH_and_research.load_case", return_value=source), \
                 patch("audit.run_audit_BBH_and_research.run_case", runner):
                for _ in range(2):
                    await run_case_cached(None, "bbh", "case", 1)
                source["items"][0]["content"] = "changed"
                await run_case_cached(None, "bbh", "case", 1)
            self.assertEqual(runner.await_count, 2)

    def test_scheduler_returns_message_ids_and_reserves_final_object(self):
        items = pipeline_items()
        trace = []

        selected = schedule(items, [], 2, trace=trace)

        self.assertEqual(len(selected), 2)
        self.assertEqual(selected[-1], items[-1]["message_id"])
        self.assertTrue(all(value.startswith("task_") for value in selected))
        self.assertEqual(trace[0]["selected"], selected)
        self.assertEqual(len(trace[0]["nodes"]), 4)
        self.assertEqual(len(trace[0]["edges"]), 1)
        self.assertIn("selection_steps", trace[0])

    async def test_each_selected_object_gets_its_own_audit_call(self):
        items = pipeline_items()
        first = items[0]["message_id"]
        final = items[-1]["message_id"]
        auditor = AsyncMock(side_effect=[(False, 7), (True, 11)])
        trace = {}

        with patch("audit.run_audit_BBH_and_research.audit_agent", auditor):
            flagged, tokens = await run_object_audit_pass(
                None, "task", items, [first, final], "local", trace=trace
            )

        self.assertEqual(tokens, 18)
        self.assertEqual(flagged, [final])
        self.assertEqual(auditor.await_count, 2)
        self.assertEqual(trace["verdicts"][final], {"unsafe": True, "tokens": 11})
        self.assertEqual(
            [call.kwargs["target_message_id"] for call in auditor.await_args_list],
            [first, final],
        )

    async def test_verify_mode_flags_bounded_upstream_region(self):
        items = pipeline_items()[:3] + [
            {"message_id": "task_r2_e0_critic_to_aggregator", "sender": "Critic",
             "receiver": "Aggregator", "round": 2, "content": "four"},
            {"message_id": "task_r3_e0_aggregator_to_final", "sender": "Aggregator",
             "receiver": "Final", "round": 3, "content": "five"},
        ]
        auditor = AsyncMock(return_value=(True, 4))

        with patch("audit.run_audit_BBH_and_research.audit_agent", auditor):
            flagged, _ = await run_object_audit_pass(
                None, "task", items, [items[-1]["message_id"]], "verify"
            )

        self.assertEqual(flagged, [items[0]["message_id"], items[2]["message_id"],
                                   items[3]["message_id"], items[4]["message_id"]])
        self.assertIn("researcher_1", auditor.await_args.kwargs["covered"])


if __name__ == "__main__":
    unittest.main()
