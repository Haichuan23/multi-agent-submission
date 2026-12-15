#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
study_output=${1:?Usage: run-bbh-branch-attempt.sh OUTPUT [--retry-failed]}
shift
attempt_name=$(basename "$study_output")
attempt_exit_file="$PWD/logs/$attempt_name.exit"
trap 'attempt_status=$?; printf "%s\n" "$attempt_status" > "$attempt_exit_file"' EXIT
exec >> "logs/$attempt_name.log" 2>&1
bash scripts/run-bbh-branch-aws.sh "$study_output" --concurrency 8 --case-concurrency 4 "$@"
