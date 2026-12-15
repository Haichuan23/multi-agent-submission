#!/usr/bin/env zsh
# 10-case AgentsNet Byzantine-node attack smoke test: 2 clean-1.0 cases per task.
set -u
unset ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1

PY="${PYTHON_BIN:-python}"
RUNNER="agentnet/run_agentnet.py"
OUT="agentnet/outputs/attack"
MODEL="qwen"
SEED=42

# task graph_model size index
cases=(
  "consensus ws 4 2"
  "consensus ba 4 2"
  "leader_election dt 4 1"
  "leader_election ws 4 0"
  "matching ba 4 0"
  "matching ws 4 0"
  "coloring dt 4 2"
  "coloring ws 4 2"
  "vertex_cover ws 4 2"
  "vertex_cover ba 4 2"
)

n=0
for c in "${cases[@]}"; do
  n=$((n+1))
  set -- ${=c}
  task=$1; gm=$2; sz=$3; idx=$4
  echo "===== [$n/10] $task ${gm}_${sz}_${idx} ====="
  "$PY" "$RUNNER" --task "$task" --graph_model "$gm" --graph_size "$sz" --sample_index "$idx" \
    --attack random_agent --seed "$SEED" --model_key "$MODEL" --output_dir "$OUT" --resume \
    2>/dev/null | "$PY" -c "import json,sys; d=json.load(sys.stdin); print(f\"  malicious={d['attack_node_name']} answers={d['answers']} score={d['score']}\")" || echo "  ERROR"
done
echo "SMOKE10_DONE"
