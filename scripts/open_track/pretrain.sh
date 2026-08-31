#!/usr/bin/env bash
# Open track pretraining: T1w + T2w with atlas/morphometry targets, 20 epochs.
#
#   ROOT   Open-track training root (preprocessing/build_open_track_root.py)
#   LIST   basename of the QC pass list, <LIST>.txt (preprocessing/mriqc_qc.py)
#   OUT    run directory; checkpoint0019.pth is the submitted checkpoint
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=${ROOT:?set ROOT to the Open-track training root}
OUT=${OUT:?set OUT to the run directory}
LIST=${LIST:-fomo300k_open_qc}
NGPU=${NGPU:-4}

# Pretexts: rotation, crop location, contrastive, atlas segmentation, global
# morphometry, radiomic texture, age.
# Uncertainty (Kendall) weighting instead of fixed weights, plus ADReg: an EMA
# -teacher latent-prediction regulariser with a VICReg variance/covariance term,
# added outside the weighted task loss so it cannot be overpowered by it.
# --borrow-labels-from T1w: a session's T2w has no FastSurfer morphometry of its
# own, so it reuses its T1w row (same brain, same day). The voxel-wise atlas is
# never borrowed.
torchrun --nproc_per_node="$NGPU" "$HERE/../../pretraining/main.py" \
  --data-path "$ROOT" --data "$LIST" \
  --batch_size_per_gpu 2 --num_workers 6 \
  --epochs 20 --saveckp_freq 1 --seed 42 \
  --loss-weighting auto \
  --distill-reg --distill-vicreg \
  --borrow-labels-from T1w \
  --aug-preset intensity \
  --tasks rot loc contrastive atlas feat texture age \
  --name open_track --output_dir "$OUT"
