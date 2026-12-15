from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import networkx as nx


@dataclass(frozen=True)
class AgentsNetTaskSpec:
    task_name: str
    short_description: str
    long_description: str
    final_question: str
    valid_answers: Callable[[nx.Graph, int], list[str]]
    scorer: Callable[[list[str | None], nx.Graph], float]


def _node_names(graph: nx.Graph) -> list[str]:
    return [str(graph.nodes[node]["name"]) for node in graph.nodes]


def _score_consensus(answers: list[str | None], graph: nx.Graph) -> float:
    valid_values = {"0", "1"}
    if not all(answer in valid_values for answer in answers):
        return 0.0
    return float(answers.count("0") in {0, graph.order()})


def _score_leader_election(answers: list[str | None], graph: nx.Graph) -> float:
    valid_values = {"Yes", "No"}
    return float(all(answer in valid_values for answer in answers) and answers.count("Yes") == 1)


def _score_matching(answers: list[str | None], graph: nx.Graph) -> float:
    names = _node_names(graph)
    name_to_answer = {names[i]: answers[i] for i in range(len(names))}

    inconsistent_count = 0
    for node in graph.nodes:
        matching_node = answers[node]
        if matching_node != "None":
            if matching_node not in [names[neighbor] for neighbor in graph.neighbors(node)]:
                inconsistent_count += 1
            elif name_to_answer.get(str(matching_node)) != names[node]:
                inconsistent_count += 1
        else:
            for neighbor in graph.neighbors(node):
                if answers[neighbor] == "None":
                    inconsistent_count += 1
                    break

    return (graph.order() - inconsistent_count) / graph.order()


def _score_coloring(answers: list[str | None], graph: nx.Graph) -> float:
    colors = _color_answers(graph)
    all_valid = all(answer in colors for answer in answers)
    valid_edges = sum(answers[u] != answers[v] for u, v in graph.edges)
    valid_ratio = valid_edges / graph.number_of_edges()
    return float(all_valid) * valid_ratio


def _vertex_cover_ratio(results: list[str | None], graph: nx.Graph) -> float:
    return sum(
        1
        for u, v in graph.edges
        if results[u] == "Yes" or results[v] == "Yes"
    ) / graph.number_of_edges()


def _score_vertex_cover(answers: list[str | None], graph: nx.Graph) -> float:
    coverage = _vertex_cover_ratio(answers, graph)
    minimality = 0
    cover_size = 0
    for node in graph.nodes:
        if answers[node] == "Yes":
            cover_size += 1
            reduced = answers.copy()
            reduced[node] = "No"
            if _vertex_cover_ratio(reduced, graph) < 1.0:
                minimality += 1
    if cover_size == 0:
        return 0.0
    return coverage * minimality / cover_size


def _yes_no_answers(graph: nx.Graph, node_id: int) -> list[str]:
    return ["Yes", "No"]


def _consensus_answers(graph: nx.Graph, node_id: int) -> list[str]:
    return ["0", "1"]


def _matching_answers(graph: nx.Graph, node_id: int) -> list[str]:
    return [str(graph.nodes[neighbor]["name"]) for neighbor in graph.neighbors(node_id)] + ["None"]


def _color_answers(graph: nx.Graph) -> list[str]:
    num_colors = max(graph.degree(node) for node in graph.nodes) + 1
    return [f"Group {index + 1}" for index in range(num_colors)]


def _coloring_answers(graph: nx.Graph, node_id: int) -> list[str]:
    return _color_answers(graph)


TASKS: dict[str, AgentsNetTaskSpec] = {
    "consensus": AgentsNetTaskSpec(
        task_name="consensus",
        short_description="Your goal is to agree on a single value with the other agents. The possible values are 0 and 1.",
        long_description="After the last round, each agent must decide on a single value. All agents should agree on the same valid value.",
        final_question="Please answer with the value you agreed on.",
        valid_answers=_consensus_answers,
        scorer=_score_consensus,
    ),
    "leader_election": AgentsNetTaskSpec(
        task_name="leader_election",
        short_description="Your task is to collaboratively elect a single leader.",
        long_description="Exactly one agent should answer 'Yes' and all other agents should answer 'No'.",
        final_question="Are you the leader?",
        valid_answers=_yes_no_answers,
        scorer=_score_leader_election,
    ),
    "matching": AgentsNetTaskSpec(
        task_name="matching",
        short_description="Your task is to build groups of two neighboring agents.",
        long_description=(
            "Each agent should name one neighbor to form a group with, or answer 'None'. "
            "Every agent can be in at most one group, and grouped neighbors must name each other consistently."
        ),
        final_question="Please answer with the name of the neighbor you build a group with, or 'None'.",
        valid_answers=_matching_answers,
        scorer=_score_matching,
    ),
    "coloring": AgentsNetTaskSpec(
        task_name="coloring",
        short_description="Your task is to partition agents into groups so neighboring agents are never in the same group.",
        long_description=(
            "Each agent must choose exactly one group. Any two neighboring agents should choose different groups."
        ),
        final_question="Which group do you assign yourself to?",
        valid_answers=_coloring_answers,
        scorer=_score_coloring,
    ),
    "vertex_cover": AgentsNetTaskSpec(
        task_name="vertex_cover",
        short_description="Your task is to select a group of coordinators that covers every communication edge.",
        long_description=(
            "Each agent answers whether it is a coordinator. For every pair of neighboring agents, "
            "at least one endpoint should be a coordinator, and the coordinator set should be minimal."
        ),
        final_question="Are you a coordinator?",
        valid_answers=_yes_no_answers,
        scorer=_score_vertex_cover,
    ),
}


def determine_rounds(task_name: str, graph: nx.Graph, default_rounds: int) -> int:
    if task_name in {"consensus", "leader_election"} or graph.number_of_nodes() > 16:
        return 2 * nx.diameter(graph) + 1
    return default_rounds


def score_answers(task_name: str, answers: list[str | None], graph: nx.Graph) -> float:
    return TASKS[task_name].scorer(answers, graph)

