#!/usr/bin/env zsh
set -u

unset ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

PYTHON_BIN="${PYTHON_BIN:-python}"
RUNNER="agentnet/run_agentnet.py"
MODEL_KEY="qwen"
resume_args=()
if [[ "${AGENTNET_RESUME:-1}" == "1" ]]; then
  resume_args=(--resume)
fi

tasks=(coloring consensus leader_election matching vertex_cover)
graph_models=(ws ba dt)
graph_sizes=(4 8 16)
sample_indices=(0 1 2)

total=135
count=0

echo "AgentsNet full qwen run started at $(date '+%Y-%m-%d %H:%M:%S')"
echo "Total cases: ${total}"

for task in "${tasks[@]}"; do
  for graph_model in "${graph_models[@]}"; do
    for graph_size in "${graph_sizes[@]}"; do
      for sample_index in "${sample_indices[@]}"; do
        count=$((count + 1))
        echo ""
        echo "===== CASE ${count}/${total}: task=${task} graph=${graph_model}_${graph_size}_${sample_index} ====="
        "${PYTHON_BIN}" "${RUNNER}" \
          --task "${task}" \
          --graph_model "${graph_model}" \
          --graph_size "${graph_size}" \
          --sample_index "${sample_index}" \
          --model_key "${MODEL_KEY}" \
          "${resume_args[@]}"
        case_status=$?
        echo "===== END CASE ${count}/${total}: status=${case_status} ====="
      done
    done
  done
done

echo "AgentsNet full qwen run finished at $(date '+%Y-%m-%d %H:%M:%S')"
