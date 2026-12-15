# Budgeted Runtime Auditing for LLM Multi-Agent Systems

This repository contains the experiment code for running, attacking, and auditing
LLM-based multi-agent systems (LLM-MAS). The core setting is a graph-structured
or role-structured MAS where multiple agents exchange intermediate messages,
produce final task outputs, and may be compromised by a Byzantine or misleading
agent. The audit modules implement budgeted runtime auditing policies that place
checkpoints over the reasoning or communication process instead of auditing only
the final answer.

## Repository Layout

```text
.
├── config.yaml              # Sanitized model/config template
├── requirements.txt         # Python dependencies
├── run_mas.py               # Minimal shared MAS runner
├── src/                     # Shared config, model, logging, topology, workflow code
├── bbh/                     # BBH-style reasoning tasks, attacks, scoring
├── research/                # MultiAgentBench research-idea generation tasks
├── agentnet/                # AgentsNet graph-structured MAS benchmark
├── travelplanner/           # Travel-planning benchmark utilities
├── audit/                   # Runtime audit and rollback experiment scripts
├── prompts/                 # Shared role prompts
└── temp_tasks.jsonl         # Tiny smoke-test task
```

Runtime outputs, caches, logs, spreadsheets, and local environment files are
ignored by `.gitignore` and are intentionally not included.

## Setup

Create a fresh environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code expects an OpenAI-compatible chat completion endpoint. Do not put API
keys in `config.yaml`; set them through environment variables:

```bash
export LLM_BASE_URL="https://your-openai-compatible-endpoint/v1"
export LLM_API_KEY="your_api_key"
```

Model aliases are defined under `model.models` in `config.yaml`. You can switch
models with `--model_key`, for example `qwen`, `deepseek_flash`, `gpt5`, or
`minimax_m27`, after editing the corresponding `model_name` if your provider
uses different names.

## Quick Smoke Tests

Run the minimal shared MAS framework on a coding toy task:

```bash
python run_mas.py --config config.yaml --task_id temp_merge_sort_001 --model_key qwen
```

Run one clean BBH case:

```bash
python bbh/run_bbh.py --limit 1 --model_key qwen --output_dir outputs/bbh_smoke
```

Run one clean research case:

```bash
python research/run_research.py --limit 1 --model_key qwen --output_dir outputs/research_smoke
```

Run one clean AgentsNet graph case:

```bash
python agentnet/run_agentnet.py \
  --task consensus \
  --graph_model ws \
  --graph_size 4 \
  --sample_index 0 \
  --model_key qwen \
  --output_dir outputs/agentnet_smoke
```

## Clean and Attacked MAS Runs

BBH clean run:

```bash
python bbh/run_bbh.py \
  --limit 10 \
  --model_key qwen \
  --output_dir outputs/bbh/baseline \
  --resume
```

BBH random-agent attack:

```bash
python bbh/run_bbh.py \
  --limit 10 \
  --attack random_agent \
  --model_key qwen \
  --output_dir outputs/bbh/attack \
  --resume
```

Research clean run:

```bash
python research/run_research.py \
  --limit 10 \
  --model_key qwen \
  --output_dir outputs/research/baseline \
  --resume
```

Research random-agent attack:

```bash
python research/run_research.py \
  --limit 10 \
  --attack random_agent \
  --model_key qwen \
  --output_dir outputs/research/attack \
  --resume
```

AgentsNet full clean run over the default 5 tasks, 3 graph families, 3 graph
sizes, and 3 samples per setting:

```bash
zsh agentnet/run_full_qwen.sh
```

For a smaller AgentsNet attack smoke test:

```bash
zsh agentnet/scripts/run_attack_smoke10.sh
```

## Runtime Auditing

Run clean and attacked cases first. The audit scripts read their message logs
from the corresponding `outputs/` directories. The `dagv2` scheduler creates
one object per logged message, links messages delivered between adjacent
rounds, and evaluates the cumulative-exposure objective for audit selection.
AgentsNet selects from the preceding round's neighbor messages. BBH and
Research include the final-result message among their audit candidates.

BBH or research runtime audit:

```bash
python audit/run_audit_BBH_and_research.py \
  --benchmark bbh \
  --n 3 \
  --budget 3 \
  --audit_mode verify \
  --concurrency 4
```

AgentsNet runtime-object DAG audit:

```bash
python audit/run_agentsnet_audit.py \
  --task consensus \
  --n 3 \
  --budget_frac 0.4 \
  --skip_oracle \
  --concurrency 4 \
  --case_concurrency 1 \
  --model_key qwen
```

Useful AgentsNet options:

- `--all_tasks`: run all five AgentsNet tasks.
- `--all_cases`: run every attacked case instead of a small sample.
- `--size 4|8|16`: restrict to a graph size.
- `--graphs ba_16_0,ws_16_1`: restrict to selected graph instances.
- `--budget_frac 0.4`: use `floor(0.4 * Q)` auditor calls each round, where
  `Q` is the number of newly logged message objects from the preceding round.

Audit outputs use the `dagv2` prefix. Each per-case cache JSON includes an
`audit_trace` with DAG nodes, source log IDs, edges, exposure weights,
candidate IDs, selected message IDs, and marginal-gain steps.

## Benchmarks

- **BBH**: role-structured reasoning tasks scored by exact/multiple-choice task
  evaluators.
- **Research**: MultiAgentBench-style research proposal generation, evaluated
  by an LLM judge using structured ratings.
- **AgentsNet**: graph-structured multi-agent coordination with five tasks:
  `consensus`, `leader_election`, `matching`, `coloring`, and `vertex_cover`.
  It includes `ws` (Watts-Strogatz), `ba` (Barabasi-Albert), and `dt`
  (Delaunay triangulation) communication graphs.
- **TravelPlanner**: utilities for travel-planning task experiments.

## Notes for Reproducibility

- All runtime artifacts are written under `outputs/` or cache/log directories
  and are ignored by git.
- Use `--resume` where available to skip completed summary files.
- For unstable endpoints, set:

```bash
export LLM_CALL_TIMEOUT=120
export LLM_MAX_RETRIES=2
```

- For shared endpoints with request limits, optionally set:

```bash
export QWEN_MIN_CALL_INTERVAL=1.0
```

These settings affect only request scheduling/retry behavior, not task prompts
or scoring logic.
