#!/usr/bin/env bash
# Methods track pretraining: FOMO300K only, 20 epochs on 4 GPUs.
#
#   CORPUS   preprocessed FOMO300K root (preprocessing/preprocess_fomo300k.py)
#   LIST     basename of the QC pass list, <LIST>.txt (preprocessing/mriqc_qc.py)
#   OUT      run directory; checkpoint0019.pth is the submitted checkpoint
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CORPUS=${CORPUS:?set CORPUS to the preprocessed FOMO300K root}
OUT=${OUT:?set OUT to the run directory}
LIST=${LIST:-fomo300k_qc}
NGPU=${NGPU:-4}

# Pretexts: rotation, crop location, age, contrastive, modality. The atlas,
# morphometry and texture heads are unavailable here: the Methods track may not
# use the segmentation-derived targets they regress, so those labels do not exist
# for this corpus. Fixed weighting (every task 1.0) rather than uncertainty
# weighting.
# Intensity-only augmentation: rot and loc predict the spatial transform, so a
# spatial augmentation here would invalidate their own labels.
torchrun --nproc_per_node="$NGPU" "$HERE/../../pretraining/main.py" \
  --data-path "$CORPUS" --data "$LIST" \
  --batch_size_per_gpu 2 --num_workers 6 \
  --epochs 20 --saveckp_freq 1 --seed 42 \
  --loss-weighting fixed \
  --aug-preset intensity \
  --tasks rot loc age contrastive modality \
  --name method_track --output_dir "$OUT"
