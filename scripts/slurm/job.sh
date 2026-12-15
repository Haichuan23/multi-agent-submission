#!/bin/bash
# Serve the models of a plan with vLLM on the allocated GPUs, then run (or resume) an experiment.
# Submit through scripts/slurm/submit.sh, which picks the account for the partition.
#   job.sh <plan> <config> <output-name> [bra-audit run args...]
# plan: scripts/slurm/plans/<plan>.txt, lines "<name> <hf-model> <gpu-slot> <mem-util> <max-len>".
# Each server's port is exported as BRA_PORT_<name>; configs reference it in base_url.
# Idempotent: finished examples and cached model calls are skipped, so requeues resume.
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/n/lab_storage/ydu_lab/alaprevo/multiagentsafety/logs/%x_%j.out
#SBATCH --error=/n/lab_storage/ydu_lab/alaprevo/multiagentsafety/logs/%x_%j.out
set -euo pipefail
PLAN=${1:?plan}; CONFIG=${2:?config}; NAME=${3:?output name}; shift 3
BASE=/n/lab_storage/ydu_lab/alaprevo/multiagentsafety
CODE=$BASE/code/$NAME          # frozen at submission by submit.sh
LOGS=$BASE/logs/servers/${SLURM_JOB_ID:-local}
mkdir -p "$LOGS" "$BASE/results"
set +u; source ~/miniconda3/etc/profile.d/conda.sh; conda activate "$BASE/env"; set -u
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/n/lab_storage/ydu_lab/alaprevo/hf_cache HF_HUB_OFFLINE=1
# Compile caches are node-local and per job: concurrent jobs compiling the same model into a
# shared NFS cache race and die with "Stale file handle".
LOCAL=${TMPDIR:-/tmp}/bra-${SLURM_JOB_ID:-$$}; mkdir -p "$LOCAL"
export VLLM_CACHE_ROOT=$LOCAL/vllm TRITON_CACHE_DIR=$LOCAL/triton \
       TORCHINDUCTOR_CACHE_DIR=$LOCAL/inductor XDG_CACHE_HOME=$LOCAL/xdg \
       VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_FLASHINFER_SAMPLER=0
echo "=== $(date) job=${SLURM_JOB_ID:-local} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) plan=$PLAN config=$CONFIG out=$NAME"
nvidia-smi --query-gpu=index,name,memory.total,compute_mode --format=csv,noheader || true
if nvidia-smi --query-gpu=compute_mode --format=csv,noheader 2>/dev/null | grep -qi exclusive \
   && [ "$(awk '!/^#/ && NF {print $3}' "$CODE/scripts/slurm/plans/$PLAN.txt" | sort | uniq -d)" ]; then
  echo "plan $PLAN shares a GPU but this node is exclusive-process; use a one-model-per-GPU plan"; exit 3
fi

# GPU slots: allocated devices in order. vLLM cannot parse MIG UUIDs; an isolated slice is device 0.
IFS=',' read -r -a DEVICES <<< "${CUDA_VISIBLE_DEVICES:-0}"
[[ "${DEVICES[0]}" == MIG-* ]] && DEVICES=(0)
PORT_BASE=$((20000 + (${SLURM_JOB_ID:-0} % 4000) * 10))
PIDS=()
# System curl breaks inside the activated env (library clash), so probe health from Python.
healthy() { python -c "import sys, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{sys.argv[1]}/health', timeout=5)" "$1" 2>/dev/null; }
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT
wait_ready() {  # name port pid
  for _ in $(seq 1 360); do
    healthy "$2" && { echo "--- $1 ready ($(date +%T))"; return 0; }
    kill -0 "$3" 2>/dev/null || { echo "server $1 died:"; tail -40 "$LOGS/$1.log"; exit 1; }
    sleep 5
  done
  echo "server $1 not ready"; tail -40 "$LOGS/$1.log"; exit 1
}
# Servers on different GPUs start in parallel; a server sharing a GPU waits for the previous one
# there (concurrent startup on one GPU misreads free memory).
declare -A SLOT_BUSY
NAMES=(); PORTS=()
i=0
while read -r name model slot util maxlen rest; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  port=$((PORT_BASE + i)); i=$((i + 1))
  export "BRA_PORT_${name}=$port"
  if [ -n "${SLOT_BUSY[$slot]:-}" ]; then wait_ready ${SLOT_BUSY[$slot]}; fi
  echo "--- serve $name=$model gpu=${DEVICES[$slot]} util=$util len=$maxlen port=$port"
  CUDA_VISIBLE_DEVICES=${DEVICES[$slot]} vllm serve "$model" --served-model-name "$model" \
    --host 127.0.0.1 --port "$port" --gpu-memory-utilization "$util" --max-model-len "$maxlen" \
    --dtype bfloat16 --seed 0 $rest > "$LOGS/$name.log" 2>&1 &
  PIDS+=($!); NAMES+=("$name"); PORTS+=("$port")
  SLOT_BUSY[$slot]="$name $port $!"
done < "$CODE/scripts/slurm/plans/$PLAN.txt"
for k in "${!NAMES[@]}"; do wait_ready "${NAMES[$k]}" "${PORTS[$k]}" "${PIDS[$k]}"; done
echo "--- all servers ready ($(date +%T))"

cd "$CODE"
export PYTHONPATH=$CODE/src   # the snapshot, not the editable install
status=0
python -m bra_audit.cli run --root "$CODE" --config "$CONFIG" --output "$BASE/results/$NAME" "$@" || status=$?
python scripts/analyze_tiers.py "$BASE/results/$NAME" || true
echo "=== $(date) done status=$status"
exit $status
