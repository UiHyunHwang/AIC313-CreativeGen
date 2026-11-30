#!/usr/bin/env bash
# New artwork: same prompts, targets chosen jointly from pre-registered new seeds.
#   bash outputs/joint_link16/run_new_targets.sh [output_dir]
set -euo pipefail
OUT=${1:-outputs/joint_link16/run_v2}
export PYTHONPATH=. OMP_NUM_THREADS=2 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
python -m outputs.joint_link16.select_targets "$OUT"   # 30 candidates + joint selection (~5 min)
python -m outputs.joint_link16.generate       "$OUT"   # ~52 min
python -m outputs.joint_link16.render         "$OUT"   # ~12 min
python -m outputs.joint_link16.verify         "$OUT"
