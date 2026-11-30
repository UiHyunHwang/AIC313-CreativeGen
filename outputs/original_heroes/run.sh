#!/usr/bin/env bash
# Original-hero version of the joint-link zoom (same method as outputs/joint_link16), then the 40 s film.
#   bash outputs/original_heroes/run.sh [output_dir]        (run from the repository root, one 20 GB GPU, ~80 min)
set -euo pipefail
OUT=${1:-outputs/original_heroes/final}
export PYTHONPATH=. OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
mkdir -p "$OUT"
python -m outputs.original_heroes.stage targets  "$OUT"   # 30 candidates + joint selection
python -m outputs.original_heroes.stage generate "$OUT"   # 1,285 tiles, board 0 recorded for the film
python -m outputs.original_heroes.stage render   "$OUT"   # boards, metrics, zoom MP4
python -m outputs.original_heroes.film           "$OUT"   # 40 s film: target -> noise -> grid -> tiles -> zoom cycle
