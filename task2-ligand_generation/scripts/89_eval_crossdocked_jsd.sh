#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if (( $# )); then
    exec python task2-ligand_generation/scripts/tools/eval_crossdocked_jsd.py "$@"
fi
E=exps/task2
python task2-ligand_generation/scripts/tools/eval_crossdocked_jsd.py \
    --run "AR=$E/baselines_pose/ar" \
    --run "Pocket2Mol=$E/baselines_pose/pocket2mol" \
    --run "DiffSBDD=$E/baselines_pose/diffsbdd" \
    --run "DecompDiff=$E/baselines_pose/decompdiff" \
    --run "FuncBind=$E/baselines_pose/funcbind" \
    --run "TargetDiff=../base_drug/eval/targetdiff" \
    --run "VoxBind=$E/_vanilla_ep923/samples/full_eval_ep923" \
    --run "CoDE=$E/voxbind_frozenenc_atomblob7_v2p1_sig0.9/samples/full_eval_ep350" \
    --workers 16 --selfcheck --out exps/task2/evaluation/_shared/260913_crossdocked_jsd/crossdocked_jsd.json
