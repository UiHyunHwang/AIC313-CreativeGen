#!/usr/bin/env bash
# Rebuild the joint-link experiment from an empty directory.
# Usage (from the repository root, creativegen environment active):
#   bash outputs/joint_link16/run.sh [output_dir]
set -euo pipefail
OUT=${1:-outputs/joint_link16/run}
export PYTHONPATH=. OMP_NUM_THREADS=2 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
python -m outputs.joint_link16.targets  "$OUT"   # 5 portraits, bit-exact check  (~1 min)
python -m outputs.joint_link16.generate "$OUT"   # joint sampling, resumable      (~51 min)
python -m outputs.joint_link16.render   "$OUT"   # boards, metrics, MP4           (~12 min)
python -m outputs.joint_link16.verify   "$OUT"
