#!/usr/bin/env bash
# Single-prompt variant: run_v2 targets, one tile prompt per hero, no background/ordinary split.
#   bash outputs/joint_link16/run_single_prompt.sh [output_dir]
set -euo pipefail
OUT=${1:-outputs/joint_link16/run_v3}
export PYTHONPATH=. OMP_NUM_THREADS=2 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
mkdir -p "$OUT"
[ -f "$OUT/targets.json" ] || python -m outputs.joint_link16.select_targets "$OUT"   # reuses cached candidates if present
python -m outputs.joint_link16.generate "$OUT" --tiles single   # ~52 min
python -m outputs.joint_link16.render   "$OUT"                  # ~12 min
python -m outputs.joint_link16.verify   "$OUT"
