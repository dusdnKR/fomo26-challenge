#!/usr/bin/env bash
# Method track finetuning: train the deployable weights for all five tasks.
#
# Run as two jobs writing two directories, then merged: a node failure during
# task3 (the longest) must not take task1 and task5 down with it.
#
#   CKPT       pretrained checkpoint (checkpoint0019.pth from pretrain.sh)
#   DATA_ROOT  directory holding Task_1 .. Task_5
#   OUT        artefact directory the containers are built from
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FT="$HERE/../../finetuning"
CKPT=${CKPT:?set CKPT to the pretrained checkpoint}
DATA_ROOT=${DATA_ROOT:?set DATA_ROOT to the FOMO26 task data root}
OUT=${OUT:?set OUT to the artefact directory}

# Tasks 1/3/5 -- end-to-end finetuning of encoder + head.
# Encoder LR 1e-5 against head LR 1e-3: how far the encoder may move from its
# pretrained weights is the adaptation knob here, not the epoch count.
# Augmentation, warmup and a held-out slice for epoch selection are part of the
# recipe, not optional extras -- these tasks ship only tens of training cases.
python -u "$FT/downstream_fomo26.py" \
  --checkpoint "$CKPT" --data-root "$DATA_ROOT" \
  --tasks task1 task3 task5 \
  --ft-epochs 25 --ft-batch-size 4 \
  --ft-lr 1e-5 --ft-head-lr 1e-3 \
  --ft-augment --ft-warmup-epochs 10 --ft-val-frac 0.1 \
  --fit-final "${OUT}_scalar"

# Tasks 2/4 -- SwinUNETR finetuning. --seg-pos 4 oversamples lesion-centred
# crops, since the foreground is a very small fraction of voxels; augmentation is
# off. --seg-depths 2,2,2,2 is MONAI's default rather than the pretraining depths
# 2,2,18,2. task2 uses FLAIR alone of its three sequences.
python -u "$FT/downstream_fomo26.py" \
  --checkpoint "$CKPT" --data-root "$DATA_ROOT" \
  --tasks task2 task4 \
  --modalities task2=flair \
  --seg-epochs 150 --seg-lr 1e-4 --seg-pos 4 --seg-samples 1 \
  --seg-depths 2,2,2,2 \
  --fit-final "${OUT}_seg"

# One artefact directory for the build; refuses to merge across checkpoints.
python -u "$FT/merge_artifacts.py" --out "$OUT" \
  --inputs "${OUT}_scalar" "${OUT}_seg"
