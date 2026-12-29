#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
py=python
jobs=3
with3d=()
common=(--keep-going --figures-only)
while (( $# )); do
    case "$1" in
        --with-3d) with3d=(--with-3d) ;;
        --existing-only) common+=(--existing-only) ;;
        --python) py=${2:?--python requires an interpreter}; shift ;;
        --jobs) jobs=${2:?--jobs requires a count}; shift ;;
        *) echo "Usage: bash figures/draw_all.sh [--python PATH] [--jobs N] [--existing-only] [--with-3d]" >&2; exit 2 ;;
    esac
    shift
done
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { echo "--jobs must be a positive integer" >&2; exit 2; }

exec 9>"${TMPDIR:-/tmp}/voxbind-draw-all.lock"
flock -n 9 || { echo "draw_all.sh is already running" >&2; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=$(mktemp -d "${TMPDIR:-/tmp}/voxbind-draw-all.XXXXXX")
printf 'logs: %s\n' "$logs"
draw() { "$py" "$here/draw.py" "$@"; }

failed=0
run() {                       # run <log name> <draw.py args...>
    local name=$1; shift
    if draw "$@" "${common[@]}" >"$logs/$name.log" 2>&1; then
        printf 'done:   %s\n' "$name"
    else
        printf 'FAILED: %s\n' "$name" >&2
        tail -n 15 "$logs/$name.log" >&2
        return 1
    fi
}

# 1. the palette sheet first
run palette-methods fig-palette-methods || failed=1

# 2. everything else, JOBS batches at a time
draw --jobs "${with3d[@]}" >"$logs/batches"
mapfile -t batches <"$logs/batches"
pids=()
for batch in "${batches[@]}"; do
    read -r -a ids <<<"$batch"
    ids=("${ids[@]/fig-palette-methods}")          # already drawn in step 1
    read -r -a ids <<<"${ids[*]}"
    (( ${#ids[@]} )) || continue
    name=${ids[0]}; (( ${#ids[@]} > 1 )) && name="${ids[0]%-*}+$(( ${#ids[@]} - 1 ))"
    run "$name" "${ids[@]}" &
    pids+=("$!")
    if (( ${#pids[@]} >= jobs )); then
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        pids=()
    fi
done
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done

# 3. the second layout of the clash box plot and the strain legend
mapfile -t layout_ids < <(draw --ids posecheck | grep -E 'clash-box|legend')
if (( ${#layout_ids[@]} )); then
    run posecheck-second-layout "${layout_ids[@]}" \
        --clash-layout horizontal --legend-layout vertical || failed=1
fi

# 4. the manuscript downloads
if [[ -f "$here/manuscript/iclr2027-figures.json" ]]; then
    draw --sync-downloads >"$logs/downloads.log" 2>&1 && echo "done:   downloads" || failed=1
fi

printf 'finished%s. logs: %s\n' "$([[ $failed == 0 ]] || echo ' WITH FAILURES')" "$logs"
exit "$failed"
