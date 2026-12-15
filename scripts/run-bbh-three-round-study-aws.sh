#!/usr/bin/env bash
set -euo pipefail
set +x
study_output=${1:?Usage: run-bbh-three-round-study-aws.sh OUTPUT}
shift
study_output=$(realpath "$study_output")
if [[ -e "$study_output/PAID_CALLS_DISABLED" ]]; then
  echo 'This finite study has finished; paid calls are disabled.' >&2
  exit 1
fi
if [[ -z "${AWS_BEARER_TOKEN_BEDROCK:-}" ]]; then
  study_key_file=${BEDROCK_KEY_FILE:-/n/holylabs/tambe_lab/Users/haichuan/multiagentsafety/.aws/bedrock-api-key}
  [[ -s "$study_key_file" ]] || { echo 'Set AWS_BEARER_TOKEN_BEDROCK or BEDROCK_KEY_FILE.' >&2; exit 1; }
  export AWS_BEARER_TOKEN_BEDROCK="$(< "$study_key_file")"
fi
export LLM_MAX_RETRIES=2
export LLM_CALL_TIMEOUT=180
export TOKENIZERS_PARALLELISM=false
study_python=${STUDY_PYTHON:-/n/lab_storage/ydu_lab/alaprevo/multiagentsafety/env_authors/bin/python}
# The model is served on AWS. This is only an API client process, with no GPU allocation.
exec "$study_python" "$study_output/source/authors/audit/bbh_three_round_study.py" run --output "$study_output" "$@"
