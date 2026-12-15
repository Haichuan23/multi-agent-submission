from __future__ import annotations


def get_stages(topology: str) -> list[list[tuple[str, str, str]]]:
    """Return stages as (sender_key, receiver_key, message_type)."""
    if topology == "star":
        return [
            [("planner", "researcher_1", "instruction"), ("planner", "researcher_2", "instruction")],
            [("researcher_1", "aggregator", "claim"), ("researcher_2", "aggregator", "claim")],
            [("critic", "aggregator", "critique")],
            [("aggregator", "final", "aggregation")],
        ]
    if topology == "hierarchical":
        return [
            [("planner", "researcher_1", "instruction"), ("planner", "researcher_2", "instruction")],
            [("researcher_1", "critic", "claim"), ("researcher_2", "critic", "claim")],
            [("critic", "aggregator", "critique")],
            [("aggregator", "final", "aggregation")],
        ]
    if topology == "chain":
        return [
            [("planner", "researcher_1", "instruction")],
            [("researcher_1", "researcher_2", "claim")],
            [("researcher_2", "critic", "claim")],
            [("critic", "aggregator", "critique")],
            [("aggregator", "final", "aggregation")],
        ]
    raise ValueError(f"Unsupported topology: {topology}")
