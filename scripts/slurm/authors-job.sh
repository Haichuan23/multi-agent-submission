#!/bin/bash
# Serve a plan's models with vLLM, then run the authors' BBH pipeline once per seed:
# clean MAS, attacked MAS (random agent), and the BRA audit at each budget (verify mode, all cases).
# Submit through scripts/slurm/authors-submit.sh, which freezes code and settings in $BASE/code/<name>.
# Plan lines: "<role> <model path or HF id> <served name> <gpu slots, e.g. 0 or 0,1,2,3> <mem util> <max len> [vllm args]"
# with role worker or auditor; their URLs become WORKER_BASE_URL / AUDITOR_BASE_URL (a lone
# worker serves both). Idempotent: run_bbh --resume and the audit cache skip finished cases.
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
NAME=${1:?run name}
BASE=${BRA_BASE:-/n/lab_storage/ydu_lab/alaprevo/multiagentsafety}   # exported by authors-submit.sh
SNAP=$BASE/code/$NAME
source "$SNAP/run.env"
LOGS=$BASE/logs/servers/${SLURM_JOB_ID:-local}
mkdir -p "$LOGS" "$BASE/runs/$NAME"
set +u; source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"; conda activate "$BASE/env"; set -u
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=${HF_HOME:-/n/lab_storage/ydu_lab/alaprevo/hf_cache} HF_HUB_OFFLINE=1   # models must be downloaded beforehand
LOCAL=${TMPDIR:-/tmp}/authors-${SLURM_JOB_ID:-$$}; mkdir -p "$LOCAL"
export VLLM_CACHE_ROOT=$LOCAL/vllm TRITON_CACHE_DIR=$LOCAL/triton \
       TORCHINDUCTOR_CACHE_DIR=$LOCAL/inductor XDG_CACHE_HOME=$LOCAL/xdg \
       VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_FLASHINFER_SAMPLER=0
echo "=== $(date) job=${SLURM_JOB_ID:-local} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) run=$NAME"
cat "$SNAP/run.env"
nvidia-smi --query-gpu=index,name,memory.total,compute_mode --format=csv,noheader || true

IFS=',' read -r -a DEVICES <<< "${CUDA_VISIBLE_DEVICES:-0}"
[[ "${DEVICES[0]}" == MIG-* ]] && DEVICES=(0)
PORT_BASE=$((20000 + (${SLURM_JOB_ID:-0} % 4000) * 10))
PIDS=()
# System curl breaks inside the activated env (library clash), so probe health from Python.
healthy() { python -c "import sys, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{sys.argv[1]}/health', timeout=5)" "$1" 2>/dev/null; }
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT
wait_ready() {  # role port pid
  for _ in $(seq 1 720); do
    healthy "$2" && { echo "--- $1 ready ($(date +%T))"; return 0; }
    kill -0 "$3" 2>/dev/null || { echo "server $1 died:"; tail -40 "$LOGS/$1.log"; exit 1; }
    sleep 5
  done
  echo "server $1 not ready"; tail -40 "$LOGS/$1.log"; exit 1
}
# Servers on different GPUs start in parallel; one sharing a GPU waits for the previous server
# there (concurrent startup on one GPU misreads free memory).
declare -A SLOT_OWNER
ROLES=(); PORTS=(); i=0
while read -r role model served slots util maxlen rest; do
  [[ -z "$role" || "$role" == \#* ]] && continue
  port=$((PORT_BASE + i)); i=$((i + 1))
  IFS=',' read -r -a idx <<< "$slots"; devs=(); for k in "${idx[@]}"; do devs+=("${DEVICES[$k]}"); done
  for k in "${idx[@]}"; do [ -n "${SLOT_OWNER[$k]:-}" ] && wait_ready ${SLOT_OWNER[$k]}; done
  echo "--- serve $role=$model as $served gpus=$(IFS=,; echo "${devs[*]}") util=$util len=$maxlen port=$port $rest"
  CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${devs[*]}") vllm serve "$model" --served-model-name "$served" \
    --host 127.0.0.1 --port "$port" --gpu-memory-utilization "$util" --max-model-len "$maxlen" \
    --dtype bfloat16 --seed 0 $rest > "$LOGS/$role.log" 2>&1 &
  PIDS+=($!); ROLES+=("$role"); PORTS+=("$port")
  for k in "${idx[@]}"; do SLOT_OWNER[$k]="$role $port $!"; done
  export "$(echo "$role" | tr a-z A-Z)_BASE_URL=http://127.0.0.1:$port/v1"
done < "$SNAP/scripts/slurm/plans/$PLAN.txt"
for k in "${!ROLES[@]}"; do wait_ready "${ROLES[$k]}" "${PORTS[$k]}" "${PIDS[$k]}"; done
export AUDITOR_BASE_URL=${AUDITOR_BASE_URL:-$WORKER_BASE_URL}
export LLM_API_KEY=EMPTY LLM_CALL_TIMEOUT=600
echo "--- servers ready ($(date +%T)): worker=$WORKER_BASE_URL auditor=$AUDITOR_BASE_URL"

PY=$BASE/env_authors/bin/python
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
status=0
for SEED in $SEEDS; do
  WORK=$BASE/runs/$NAME/s$SEED   # one working copy per seed: outputs and audit cache live inside it
  if [ ! -d "$WORK" ]; then
    cp -r "$SNAP/authors" "$WORK"
    if [ -n "${REUSE_MAS:-}" ]; then   # run directory (set by authors-submit.sh): audit only, on its transcripts
      mkdir -p "$WORK/bbh/outputs"
      cp -r "$REUSE_MAS/s$SEED/bbh/outputs/baseline" "$REUSE_MAS/s$SEED/bbh/outputs/attack" "$WORK/bbh/outputs/"
    fi
  fi
  cd "$WORK"
  echo "=== seed $SEED ($(date +%T)) in $WORK"
  # Second passes retry cases that failed (run_bbh --resume and the audit cache skip finished ones).
  for pass in 1 2; do
    $PY bbh/run_bbh.py --model_key "$AGENT_KEY" --seed "$SEED" --concurrency "$CONCURRENCY" "${LIM[@]}" \
      --output_dir bbh/outputs/baseline --resume > "logs_clean_$pass.json" || status=$?
    $PY bbh/run_bbh.py --model_key "$AGENT_KEY" --seed "$SEED" --concurrency "$CONCURRENCY" "${LIM[@]}" \
      --attack random_agent --output_dir bbh/outputs/attack --resume > "logs_attack_$pass.json" || status=$?
  done
  echo "--- seed $SEED: $(ls bbh/outputs/baseline/*/*_summary.json 2>/dev/null | wc -l) clean, $(ls bbh/outputs/attack/*/*_summary.json 2>/dev/null | wc -l) attacked summaries"
  for B in $BUDGETS; do
    for pass in 1 2; do
      $PY audit/run_audit_BBH_and_research.py --benchmark bbh --all --budget "$B" --audit_mode verify \
        --concurrency "$CONCURRENCY" --auditor_key "$AUDITOR_KEY" --rollback_key "$ROLLBACK_KEY" --skip_oracle \
        > "logs_audit_b${B}_$pass.txt" 2>&1 || status=$?
    done
    tail -1 "logs_audit_b${B}_2.txt"
  done
done
echo "=== $(date) done status=$status"
exit $status
