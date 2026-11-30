#!/usr/bin/env bash
# Reproduce the final artwork from an empty directory on one 20 GB GPU (~75 min).
#   bash outputs/joint_link16/run.sh [output_dir]        (run from the repository root)
# Optional: RECORD=1 also records board 4 and films its sampling (thor_from_hulk_denoising.mp4).
set -euo pipefail
OUT=${1:-outputs/joint_link16/final}
export PYTHONPATH=. OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
mkdir -p "$OUT"
python -m outputs.joint_link16.targets  "$OUT"                                   # 1. 30 candidates, selection, Spider-Man scene (~6 min)
python -m outputs.joint_link16.generate "$OUT" ${RECORD:+--record-board 4}       # 2. joint sampling of 1,285 tiles (~52 min)
python -m outputs.joint_link16.render   "$OUT"                                   # 3. boards, metrics, MP4 (~12 min)
python -m outputs.joint_link16.verify   "$OUT"                                   # 4. checks + byte comparison with expected.json
if [ -n "${RECORD:-}" ]; then
  python -m outputs.joint_link16.visualize "$OUT" --board 4 --video "$OUT/thor_from_hulk_denoising.mp4"   # ~10 min
fi
