#!/usr/bin/env bash
# run_v5: run_v4 targets and single tile prompts, with the flare fix (--bright coarse).
#   bash outputs/joint_link16/run_flare_fix.sh [source_run] [output_dir]
set -euo pipefail
SRC=${1:-outputs/joint_link16/run_v4}
OUT=${2:-outputs/joint_link16/run_v5}
export PYTHONPATH=. OMP_NUM_THREADS=2 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
mkdir -p "$OUT"
cp -r "$SRC/targets" "$SRC/targets.json" "$OUT/"
python -m outputs.joint_link16.generate "$OUT" --tiles single --bright coarse   # ~52 min
python -m outputs.joint_link16.render   "$OUT"                                 # ~12 min
python -m outputs.joint_link16.verify   "$OUT"
