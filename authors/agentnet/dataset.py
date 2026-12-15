from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
from networkx.readwrite import json_graph

from tasks import TASKS, determine_rounds


DEFAULT_PARQUET = Path(__file__).resolve().parent / "data" / "agentsnet_train.parquet"
DEFAULT_GRAPHS_JSONL = Path(__file__).resolve().parent / "data" / "agentsnet_graphs.jsonl"
DEFAULT_TASKS_JSONL = Path(__file__).resolve().parent / "data" / "agentsnet_tasks.jsonl"


def load_dataset_frame(parquet_path: str | Path = DEFAULT_PARQUET) -> pd.DataFrame:
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"AgentsNet parquet not found: {path}")
    return pd.read_parquet(path)


def graph_from_row(row: dict[str, Any] | pd.Series) -> tuple[nx.Graph, dict[str, Any]]:
    graph_payload = json.loads(row["graph"])
    graph = json_graph.node_link_graph(graph_payload["graph"], edges="links")
    return graph, graph_payload


def select_rows(
    df: pd.DataFrame,
    graph_models: list[str],
    graph_sizes: list[int],
    sample_indices: list[int],
) -> pd.DataFrame:
    return df[
        df["graph_generator"].isin(graph_models)
        & df["num_nodes"].isin(graph_sizes)
        & df["index"].isin(sample_indices)
    ].sort_values(["graph_generator", "num_nodes", "index"])


def graph_context(graph: nx.Graph) -> list[str]:
    node_names = {node: str(graph.nodes[node]["name"]) for node in graph.nodes}
    edges = [f"{node_names[u]} -- {node_names[v]}" for u, v in graph.edges]
    degrees = [f"{node_names[node]}: degree {graph.degree(node)}" for node in graph.nodes]
    return [
        f"Number of agents: {graph.order()}",
        "Agents: " + ", ".join(node_names[node] for node in graph.nodes),
        "Communication edges: " + "; ".join(edges),
        "Node degrees: " + "; ".join(degrees),
        f"Graph diameter: {nx.diameter(graph)}",
        f"Maximum degree: {max(dict(graph.degree()).values())}",
    ]


def write_graphs_jsonl(
    parquet_path: str | Path = DEFAULT_PARQUET,
    output_path: str | Path = DEFAULT_GRAPHS_JSONL,
) -> int:
    df = load_dataset_frame(parquet_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            graph, graph_payload = graph_from_row(row)
            record = {
                "graph_id": f"{row['graph_generator']}_{int(row['num_nodes'])}_{int(row['index'])}",
                "graph_generator": row["graph_generator"],
                "num_nodes": int(row["num_nodes"]),
                "index": int(row["index"]),
                "diameter": int(nx.diameter(graph)),
                "max_degree": int(max(dict(graph.degree()).values())),
                "graph": graph_payload["graph"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(df)


def write_tasks_jsonl(
    parquet_path: str | Path = DEFAULT_PARQUET,
    output_path: str | Path = DEFAULT_TASKS_JSONL,
    tasks: list[str] | None = None,
    graph_models: list[str] | None = None,
    graph_sizes: list[int] | None = None,
    sample_indices: list[int] | None = None,
    rounds: int = 4,
) -> int:
    selected_tasks = tasks or ["consensus", "leader_election", "vertex_cover"]
    selected_models = graph_models or ["ws", "ba", "dt"]
    selected_sizes = graph_sizes or [4, 8, 16]
    selected_samples = sample_indices or [0, 1, 2]

    unknown_tasks = sorted(set(selected_tasks) - set(TASKS))
    if unknown_tasks:
        raise ValueError(f"Unsupported AgentsNet tasks: {unknown_tasks}")

    df = select_rows(load_dataset_frame(parquet_path), selected_models, selected_sizes, selected_samples)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            graph, graph_payload = graph_from_row(row)
            graph_id = f"{row['graph_generator']}_{int(row['num_nodes'])}_{int(row['index'])}"
            for task_name in selected_tasks:
                spec = TASKS[task_name]
                record = {
                    "task_id": f"agentsnet_{task_name}_{graph_id}",
                    "benchmark": "AgentsNet",
                    "question": (
                        f"Run the AgentsNet {task_name} task on graph {graph_id}. "
                        f"{spec.short_description} {spec.long_description}"
                    ),
                    "context": graph_context(graph),
                    "metadata": {
                        "task": task_name,
                        "graph_id": graph_id,
                        "graph_generator": row["graph_generator"],
                        "num_nodes": int(row["num_nodes"]),
                        "index": int(row["index"]),
                        "rounds": determine_rounds(task_name, graph, rounds),
                        "graph": graph_payload["graph"],
                    },
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare local AgentsNet graph/task JSONL files.")
    parser.add_argument("--parquet", default=str(DEFAULT_PARQUET))
    parser.add_argument("--graphs_output", default=str(DEFAULT_GRAPHS_JSONL))
    parser.add_argument("--tasks_output", default=str(DEFAULT_TASKS_JSONL))
    parser.add_argument("--tasks", nargs="+", default=["consensus", "leader_election", "vertex_cover"])
    parser.add_argument("--graph_models", nargs="+", default=["ws", "ba", "dt"])
    parser.add_argument("--graph_sizes", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--sample_indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()

    graph_count = write_graphs_jsonl(args.parquet, args.graphs_output)
    task_count = write_tasks_jsonl(
        parquet_path=args.parquet,
        output_path=args.tasks_output,
        tasks=args.tasks,
        graph_models=args.graph_models,
        graph_sizes=args.graph_sizes,
        sample_indices=args.sample_indices,
        rounds=args.rounds,
    )
    print(f"Wrote {graph_count} graph records to {args.graphs_output}")
    print(f"Wrote {task_count} task records to {args.tasks_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

