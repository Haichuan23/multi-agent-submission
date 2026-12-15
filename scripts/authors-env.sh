#!/bin/bash
# Environments for the authors' code (authors/), under $BRA_BASE. Login-node safe: installs only.
#   $BRA_BASE/env          conda env with vLLM 0.21.0, which serves the models in the Slurm jobs
#   $BRA_BASE/env_authors  venv with the client: authors/requirements.txt, with autogen pinned to
#                          0.7.5 (the last release before the paper; the code ships unpinned)
# Existing envs are kept; rerunning only syncs the client packages.
set -euo pipefail
BASE=${BRA_BASE:-/n/lab_storage/ydu_lab/alaprevo/multiagentsafety}
mkdir -p "$BASE"
if [ ! -x "$BASE/env/bin/vllm" ]; then
  source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
  export CONDA_PKGS_DIRS=$BASE/cache/conda_pkgs PIP_CACHE_DIR=$BASE/cache/pip
  [ -x "$BASE/env/bin/python" ] || conda create -y -p "$BASE/env" python=3.11
  "$BASE/env/bin/pip" install -q "vllm==0.21.0" --only-binary=llguidance
fi
ENV=$BASE/env_authors
[ -x "$ENV/bin/python" ] || "$BASE/env/bin/python" -m venv "$ENV"
PIP_CACHE_DIR=$BASE/cache/pip "$ENV/bin/pip" install -q -r "$(dirname "$0")/authors-requirements.txt"
"$ENV/bin/pip" freeze > "$BASE/env_authors.freeze.txt"
echo "ok: $BASE/env (vllm $("$BASE/env/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null)), $ENV ($("$ENV/bin/python" --version))"
