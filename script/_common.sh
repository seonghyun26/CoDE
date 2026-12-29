#!/usr/bin/env bash
set -uo pipefail
_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$_COMMON_DIR/.." && pwd)"
DATA_ROOT="$REPO_ROOT/dataset/data"
VOXBIND_ENV=voxbind
VOXEVAL_ENV=voxeval
log()  { echo "[$(date '+%F %T')] $*"; }
die()  { echo "[$(date '+%F %T')] ERROR: $*" >&2; exit 1; }

# Resolve a conda-family launcher once (conda / mamba / micromamba). All three
# accept `run -n <env> <cmd...>`.
_resolve_conda() {
    for c in micromamba mamba conda; do
        command -v "$c" >/dev/null 2>&1 && { echo "$c"; return; }
    done
    return 1
}
CONDA_LAUNCHER="$(_resolve_conda || true)"

# Run a command inside a named conda env. Usage: conda_run <env> <cmd...>
conda_run() {
    local env="$1"; shift
    [ -n "$CONDA_LAUNCHER" ] || die "no conda/mamba/micromamba on PATH; run 00_setup_env.sh or use the Docker image"
    if [ "$CONDA_LAUNCHER" = "conda" ]; then
        conda run --no-capture-output -n "$env" "$@"
    else
        "$CONDA_LAUNCHER" run -n "$env" "$@"
    fi
}

# Absolute Python path for a named environment.
env_python() {
    local env="$1"
    conda_run "$env" python -c 'import sys; print(sys.executable)' 2>/dev/null
}

# Assert an env exists early with a friendly message.
require_env() {
    local env="$1"
    env_python "$env" >/dev/null 2>&1 || \
        die "conda env '$env' not found — run: bash $_COMMON_DIR/00_setup_env.sh (or use the Docker image)"
}

require_data() {  # require_data <relative-path-under-DATA_ROOT> <human hint>
    [ -e "$DATA_ROOT/$1" ] || die "missing $DATA_ROOT/$1 — $2"
}

banner() { echo; echo "==== $* ===="; }
