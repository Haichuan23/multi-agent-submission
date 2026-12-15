import unittest

from audit.detection_delay import (
    aggregate_delay, detection_delay, evaluate_trace, pipeline_delay, version_agentsnet_trace,
)


def record(t, nodes, edges=(), verdicts=None, regions=None):
    return {"decision_round": t,
            "nodes": [{"id": key, "evaluation_id": identity, "is_malicious": malicious}
                      for key, identity, malicious in nodes],
            "edges": list(edges), "verdicts": verdicts or {}, "regions": regions or {}}


class DetectionDelayTests(unittest.TestCase):
    def test_logged_repair_creates_new_honest_generation(self):
        nodes = [{"id": "m", "round": 0, "agent": "A"}]
        old = [{"decision_round": 1, "nodes": nodes, "edges": [],
                "verdicts": {"m": {"unsafe": True, "affected_agents": ["A"]}},
                "regions": {"m": ["m"]}, "rollback_start": 0},
               {"decision_round": 2, "nodes": nodes, "edges": [],
                "verdicts": {"m": {"unsafe": True}}, "regions": {"m": ["m"]}}]
        records = version_agentsnet_trace(old, {"A"})
        self.assertNotEqual(records[0]["nodes"][0]["evaluation_id"],
                            records[1]["nodes"][0]["evaluation_id"])
        self.assertTrue(records[0]["nodes"][0]["is_malicious"])
        self.assertFalse(records[1]["nodes"][0]["is_malicious"])
        self.assertNotIn("evaluation_id", old[0]["nodes"][0])
        self.assertEqual(evaluate_trace(records, 2)["malicious_message_count"], 1)

    def test_equations_dynamic_children_late_birth_and_miss(self):
        # a waits at t=1,2; b is never detected and waits at t=2,3,4.
        snapshots = {1: {}, 2: {"a": ["x", "y", "y"], "b": ["x"]},
                     3: {"b": ["x"]}, 4: {"b": ["x", "y"]}}
        result = detection_delay(4, {"a": 1, "b": 2}, {"a": 3}, snapshots)
        self.assertEqual(result["add"], 2.5)
        self.assertEqual(result["gw_add"], 5.5)  # (1+3 + 2+2+3)/2
        self.assertEqual(result["undetected_message_count"], 1)

    def test_same_tick_clean_and_after_horizon(self):
        self.assertEqual(detection_delay(1, {"m": 1}, {"m": 1}, {1: {}})["add"], 0)
        self.assertEqual(detection_delay(1, {"m": 1}, {"m": 2}, {1: {}})["add"], 1)
        self.assertIsNone(detection_delay(1, {}, {"false_alarm": 1}, {1: {}})["add"])

    def test_descendants_grow_until_detection_or_horizon(self):
        snapshots = {
            1: {"m": ["b"]},
            2: {"m": ["b"], "b": ["c"]},
            3: {"m": ["b"], "b": ["c"], "c": ["d"]},
            4: {"m": ["b"], "b": ["c"], "c": ["d"], "d": ["e"]},
        }
        detected = detection_delay(4, {"m": 1}, {"m": 3}, snapshots)
        self.assertEqual(detected["add"], 2)
        self.assertEqual(detected["gw_add"], 2 + 3)
        missed = detection_delay(4, {"m": 1}, {}, snapshots)
        self.assertEqual(missed["add"], 4)
        self.assertEqual(missed["gw_add"], 2 + 3 + 4 + 5)

    def test_diamond_counts_shared_descendant_once_in_trace(self):
        nodes = [(key, key, key == "m") for key in ("m", "b", "c", "d")]
        edges = [("m", "b"), ("m", "c"), ("b", "d"), ("c", "d")]
        result = evaluate_trace([record(1, nodes, edges)], 2)
        self.assertEqual(result["add"], 2)
        self.assertEqual(result["gw_add"], 8)  # (self + 3 descendants) * 2
        self.assertEqual(result["region_gw_add"], 8)
        self.assertEqual(result["delay_metrics_version"], 2)
        self.assertEqual(result["delay_weight"], "1_plus_visible_descendant_count")

    def test_invalid_time_data_is_not_silently_accepted(self):
        with self.assertRaises(ValueError):
            detection_delay(2, {"m": 1}, {}, {1: {}})
        with self.assertRaises(ValueError):
            detection_delay(2, {"m": 2}, {"m": 1}, {1: {}, 2: {}})

    def test_downstream_alarm_is_not_source_identification(self):
        nodes = [("m", "m", True), ("h", "h", False)]
        records = [record(1, nodes, [("m", "h")]),
                   record(2, nodes, [("m", "h")], {"h": {"unsafe": True}},
                          {"h": ["m", "h"]})]
        result = evaluate_trace(records, 3)
        self.assertEqual(result["add"], 3)
        self.assertEqual(result["region_add"], 1)
        self.assertEqual(result["gw_add"], 6)

    def test_replacement_cannot_detect_original_and_edges_arrive_later(self):
        records = [record(1, [("m", "original", True)]),
                   record(2, [("m", "original", True), ("h", "child", False)], [("m", "h")]),
                   record(3, [("m", "replacement", False)], verdicts={"m": {"unsafe": True}})]
        result = evaluate_trace(records, 3)
        self.assertEqual(result["malicious_message_count"], 1)
        self.assertEqual(result["add"], 3)
        self.assertEqual(result["gw_add"], 5)  # 1 + 2 + 2
        self.assertEqual(result["region_add"], 3)

    def test_multiple_malicious_messages_from_same_agent_are_distinct(self):
        result = evaluate_trace([record(1, [("m0", "a:r0", True)]),
                                 record(2, [("m0", "a:r0", True), ("m1", "a:r1", True)])], 2)
        self.assertEqual(result["malicious_message_count"], 2)
        self.assertEqual(result["add"], 1.5)

    def test_offline_pipeline_does_not_backdate_detection(self):
        items = [{"message_id": "m", "round": 0, "sender": "A", "receiver": "B", "is_malicious": True},
                 {"message_id": "h", "round": 1, "sender": "B", "receiver": "Final", "is_malicious": False}]
        trace = [{"verdicts": {"m": {"unsafe": True}}, "regions": {"m": ["m"]}}]
        result = pipeline_delay(items, trace)
        self.assertEqual(result["delay_horizon"], 2)
        self.assertEqual(result["add"], 1)
        self.assertEqual(result["gw_add"], 1)  # child appears on detection tick

    def test_micro_average_uses_all_malicious_messages(self):
        one = evaluate_trace([record(1, [("a", "a", True)])], 4)
        two = evaluate_trace([record(1, [("b", "b", True), ("c", "c", True)],
                                     verdicts={"b": {"unsafe": True}, "c": {"unsafe": True}})], 1)
        result = aggregate_delay([one, two])
        self.assertEqual(result["add"], 4/3)
        self.assertEqual(result["undetected_message_count"], 1)
        self.assertFalse(aggregate_delay([one, {}])["delay_metrics_available"])
        legacy = dict(one, delay_metrics_version=1)
        self.assertFalse(aggregate_delay([one, legacy])["delay_metrics_available"])


if __name__ == "__main__":
    unittest.main()
