#!/usr/bin/env bash
# run_v4: run_v3 with the Spider-Man target redrawn from a prompt that names a background.
#   bash outputs/joint_link16/run_spider_scene.sh [source_run] [output_dir]
set -euo pipefail
SRC=${1:-outputs/joint_link16/run_v3}
OUT=${2:-outputs/joint_link16/run_v4}
export PYTHONPATH=. OMP_NUM_THREADS=2 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
python -m outputs.joint_link16.swap_target "$SRC" "$OUT" --variant spider_man_scene   # ~1 min
python -m outputs.joint_link16.generate    "$OUT" --tiles single                        # ~52 min
python -m outputs.joint_link16.render      "$OUT"                                       # ~12 min
python -m outputs.joint_link16.verify      "$OUT"
