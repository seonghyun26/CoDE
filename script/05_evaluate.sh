#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/_common.sh"

evaluate() {
    conda_run "$VOXEVAL_ENV" python "$here/../task2-ligand_generation/evaluation/eval.py" "$@"
}

case "${1:-}" in
    -h|--help) evaluate --help; exit 0 ;;
    ""|-*) echo "Usage: bash script/05_evaluate.sh RUN_DIR [options]" >&2; exit 2 ;;
esac

run_dir=$1
shift
require_env "$VOXEVAL_ENV"
version="$(conda_run "$VOXEVAL_ENV" python -c 'from importlib.metadata import version; print(version("vina"))')"
[[ "$version" == 1.2.2 ]] || die "Expected Vina 1.2.2 in $VOXEVAL_ENV, found $version"

if [[ ! -d "$run_dir" ]]; then
    [[ " $* " == *" --meta "* ]] || die "Sampling directory does not exist: $run_dir"
    mkdir -p -- "$run_dir"
fi
evaluate "$run_dir" --metrics quality,vina,posecheck,posebusters --workers 8 "$@" 2>&1 | tee -a "$run_dir/evaluate.log"
