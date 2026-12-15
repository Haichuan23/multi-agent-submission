from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import networkx as nx

AGENTNET_DIR = Path(__file__).resolve().parents[1]
if str(AGENTNET_DIR) not in sys.path:
    sys.path.insert(0, str(AGENTNET_DIR))

from run_agentnet import _case_output_paths, _round_prompt, _should_skip_case, _system_prompt


def _graph() -> nx.Graph:
    graph = nx.complete_graph(3)
    nx.set_node_attributes(graph, {0: "Jason", 1: "Sara", 2: "Marilyn"}, "name")
    return graph


class RunnerPromptTests(unittest.TestCase):
    def test_coloring_system_prompt_includes_deterministic_tie_breaker(self) -> None:
        prompt = _system_prompt(_graph(), 0, "coloring", 4)

        self.assertIn("deterministic tie-breaker", prompt)
        self.assertIn("Your node id is 0", prompt)
        self.assertIn("Group 1", prompt)

    def test_round_prompt_includes_short_coloring_history_before_final_answer(self) -> None:
        prompt, is_final = _round_prompt(
            _graph(),
            0,
            {"Sara": "Confirmed. I will choose Group 2."},
            rounds_left=0,
            task_name="coloring",
            local_history=[
                "You sent to Sara: I will choose Group 1.",
                "You received from Sara: Confirmed. I will choose Group 2.",
            ],
        )

        self.assertIs(is_final, True)
        self.assertIn("Your local communication memory so far", prompt)
        self.assertIn("You sent to Sara: I will choose Group 1.", prompt)
        self.assertIn("You received from Sara: Confirmed. I will choose Group 2.", prompt)
        self.assertIn("do not blindly copy neighbors", prompt)

    def test_non_coloring_prompt_omits_local_history_block(self) -> None:
        prompt, is_final = _round_prompt(
            _graph(),
            0,
            {"Sara": "I suggest 0."},
            rounds_left=0,
            task_name="consensus",
            local_history=["You sent to Sara: I suggest 1."],
        )

        self.assertIs(is_final, True)
        self.assertNotIn("Your local communication memory", prompt)

    def test_matching_system_prompt_includes_pairing_protocol(self) -> None:
        prompt = _system_prompt(_graph(), 0, "matching", 4)

        self.assertIn("Matching-specific guidance", prompt)
        self.assertIn("proposal-accept-confirm protocol", prompt)
        self.assertIn("Your node id is 0", prompt)

    def test_matching_round_prompt_includes_short_history(self) -> None:
        prompt, is_final = _round_prompt(
            _graph(),
            0,
            {"Sara": "I accept Jason as my partner."},
            rounds_left=0,
            task_name="matching",
            local_history=[
                "You sent to Sara: I propose to pair with Sara.",
                "You received from Sara: I accept Jason as my partner.",
            ],
        )

        self.assertIs(is_final, True)
        self.assertIn("Your local communication memory so far", prompt)
        self.assertIn("I propose to pair with Sara", prompt)
        self.assertIn("I accept Jason as my partner", prompt)

    def test_vertex_cover_system_prompt_includes_lower_id_cover_rule(self) -> None:
        prompt = _system_prompt(_graph(), 0, "vertex_cover", 4)

        self.assertIn("Vertex-cover-specific guidance", prompt)
        self.assertIn("Answer Yes iff you have at least one neighbor with a larger node id", prompt)
        self.assertIn("Your node id is 0", prompt)

    def test_case_outputs_are_grouped_by_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            message_log, summary = _case_output_paths(Path(tmp), "coloring", "ws", 4, 0)

        self.assertEqual(message_log.parent.name, "coloring")
        self.assertEqual(summary.parent.name, "coloring")
        self.assertEqual(message_log.name, "agentsnet_coloring_ws_4_0_messages.jsonl")
        self.assertEqual(summary.name, "agentsnet_coloring_ws_4_0_summary.json")

    def test_resume_skips_completed_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, summary = _case_output_paths(Path(tmp), "leader_election", "ws", 4, 0)
            summary.parent.mkdir(parents=True)
            summary.write_text('{"score": 1.0, "answers": ["Yes", "No"]}', encoding="utf-8")

            self.assertTrue(_should_skip_case(summary, resume=True))
            self.assertFalse(_should_skip_case(summary, resume=False))


if __name__ == "__main__":
    unittest.main()
