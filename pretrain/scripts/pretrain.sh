#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../voxbind/scripts/lib/common.sh
source "$SCRIPT_DIR/../../voxbind/scripts/lib/common.sh"

VOXBIND_CALLER="pretrain.sh"
PRE="$(cd "$SCRIPT_DIR/.." && pwd)"
TORCHRUN=""
CONFIG_NAME="pretrain"
EXPERIMENT=""
GPUS=""
NAME=""
RUN_LOG=""
DRY_RUN=0
HYDRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: bash pretrain/scripts/pretrain.sh --experiment NAME --gpus 0-3 [-- OVERRIDES...]

Options:
  --experiment NAME   Compose configs/experiment/NAME.yaml into the base
                      pretrain config.
  --config-name NAME  Hydra config name (default: pretrain).
  --name NAME         Override exp_name and the default log filename.
  --gpus SPEC         Comma list or range, e.g. 0,1 or 4-7.
  --torchrun PATH     Path to the torchrun executable.
  --log FILE          Append stdout/stderr to FILE (default: log/<exp_name>.log).
  --dry-run           Print the resolved command without launching.
  -- OVERRIDES...     Hydra overrides, e.g. num_epochs=200 model.depth=24.

EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --torchrun) TORCHRUN="${2:?--torchrun requires a path}"; shift 2;;
        --experiment)  EXPERIMENT="${2:?--experiment requires a value}"; shift 2;;
        --config-name|--config)
                       CONFIG_NAME="${2:?--config-name requires a value}"; shift 2;;
        --name)        NAME="${2:?--name requires a value}"; shift 2;;
        --gpus)        GPUS="${2:?--gpus requires a value}"; shift 2;;
        --log)         RUN_LOG="${2:?--log requires a value}"; shift 2;;
        --dry-run)     DRY_RUN=1; shift;;
        -h|--help)     usage; exit 0;;
        --)            shift; HYDRA_ARGS=("$@"); break;;
        *)             voxbind_die "unknown argument '$1' (use --help)";;
    esac
done

CONFIG_FILE="$PRE/configs/$CONFIG_NAME.yaml"
[[ -f "$CONFIG_FILE" ]] || voxbind_die "Hydra config not found: $CONFIG_FILE"
if [[ -n "$EXPERIMENT" ]]; then
    EXPERIMENT_FILE="$PRE/configs/experiment/$EXPERIMENT.yaml"
    [[ -f "$EXPERIMENT_FILE" ]] ||
        voxbind_die "experiment preset not found: $EXPERIMENT_FILE"
fi
[[ -n "$GPUS" ]] || voxbind_die "--gpus is required"
if [[ -z "$TORCHRUN" ]]; then
    prefix="$(voxbind_conda_prefix voxbind || true)"
    if [[ -x "$prefix/bin/torchrun" ]]; then TORCHRUN="$prefix/bin/torchrun"; else TORCHRUN="$(command -v torchrun || true)"; fi
fi
[[ -x "$TORCHRUN" ]] || voxbind_die "torchrun unavailable; pass --torchrun PATH"

CUDA_LIST="$(voxbind_expand_gpus "$GPUS")" ||
    voxbind_die "invalid --gpus specification '$GPUS'"
NPROC="$(voxbind_gpu_count "$CUDA_LIST")"

if [[ -z "$NAME" && -n "$EXPERIMENT" ]]; then
    NAME="$(awk '$1 == "exp_name:" && $2 != "???" {print $2; exit}' "$EXPERIMENT_FILE")"
fi
if [[ -z "$NAME" ]]; then
    NAME="$(awk '$1 == "exp_name:" && $2 != "???" {print $2; exit}' "$CONFIG_FILE")"
fi
[[ -n "$NAME" ]] ||
    voxbind_die "could not derive exp_name from the config; pass --name"
[[ -n "$RUN_LOG" ]] || RUN_LOG="$PRE/../exps/pretrain/log/$NAME.log"

CMD=(
    "$TORCHRUN"
    --standalone
    --nproc_per_node="$NPROC"
    train_density.py
    --config-name="$CONFIG_NAME"
)
[[ -z "$EXPERIMENT" ]] || CMD+=("+experiment=$EXPERIMENT")
CMD+=("exp_name=$NAME")
(( ${#HYDRA_ARGS[@]} == 0 )) || CMD+=("${HYDRA_ARGS[@]}")

voxbind_log "pretrain config=$CONFIG_NAME experiment=${EXPERIMENT:-none} run=$NAME"
voxbind_log "GPUs=$CUDA_LIST nproc=$NPROC log=$RUN_LOG"
if [[ "$DRY_RUN" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q \\\n' "$CUDA_LIST"
    voxbind_print_command "${CMD[@]}"
    exit 0
fi

mkdir -p "$(dirname "$RUN_LOG")"
cd "$PRE" || voxbind_die "cannot cd to $PRE"
CUDA_VISIBLE_DEVICES="$CUDA_LIST" "${CMD[@]}" >> "$RUN_LOG" 2>&1
RC=$?
voxbind_log "$NAME finished with exit code $RC"
exit "$RC"
