<div align="center">

# FOMO26 Challenge

**Method Track & Open Track submission: multi-task SSL pretraining of a 3D SwinUNETR encoder**

[![FOMO26 · MICCAI 2026](https://img.shields.io/badge/FOMO26-MICCAI%202026-0A66C2?style=flat-square)](https://fomo26.github.io/)&nbsp;
[![Press](https://img.shields.io/badge/Press-KHU%20News-8B0029?style=flat-square)](https://news.khu.ac.kr/news_kor/user/webzine/gType.do?wcId=4300)&nbsp;
[![Dataset](https://img.shields.io/badge/Dataset-FOMO300K-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/FOMO-MRI/FOMO300K)&nbsp;
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)&nbsp;
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)&nbsp;
[![License](https://img.shields.io/badge/License-Apache_2.0-green?style=flat-square)](LICENSE)

</div>

---

## Overview

The [FOMO26 challenge](https://fomo26.github.io/) asks for a single brain MRI foundation model that transfers to many clinical tasks at once: the same pretrained encoder is evaluated on classification, segmentation and regression, on representation quality, and on fairness across demographic groups and acquisition conditions.

This repository is the MICCAI 2026 submission for both the Method and Open tracks. A single SwinUNETR (SwinViT) encoder is pretrained on the [FOMO300K](https://huggingface.co/datasets/FOMO-MRI/FOMO300K) brain MRI dataset with a set of multi-task self-supervised pretexts, then finetuned once per downstream task and shipped as one Apptainer container per challenge queue.

## Paper

Paper in preparation.

## Method

<table width="100%">
<thead>
<tr>
<th></th>
<th width="5000">Methods track</th>
<th width="5000">Open track</th>
</tr>
</thead>
<tbody>
<tr>
<td>Pretraining&nbsp;data</td>
<td>FOMO300K, T1w + T2w</td>
<td>FOMO300K T1w + T2w with atlas / morphometry targets</td>
</tr>
<tr>
<td>Pretexts</td>
<td><code>rot loc age contrastive modality</code></td>
<td><code>rot loc contrastive atlas feat texture age</code></td>
</tr>
<tr>
<td>Loss&nbsp;weighting</td>
<td>fixed (all 1.0, atlas 0.2)</td>
<td>uncertainty (Kendall)</td>
</tr>
<tr>
<td>Extra&nbsp;objective</td>
<td>—</td>
<td>ADReg EMA-teacher distillation + VICReg</td>
</tr>
<tr>
<td>Augmentation</td>
<td>intensity only</td>
<td>intensity only</td>
</tr>
<tr>
<td>Schedule</td>
<td>20 epochs, 4×A100, batch 2/GPU, seed 42</td>
<td>same</td>
</tr>
</tbody>
</table>

Encoder: `embed_dim=48`, `depths=[2,2,18,2]`, `num_heads=[3,6,12,24]`,
patch 2, window 7, `in_chans=1` — 350 tensors, 18.4M parameters.

## Repository layout

```
preprocessing/   FOMO300K -> training-ready volumes, and the QC pass list
pretraining/     multi-task SSL; main.py is the entry point
finetuning/      per-task finetuning that produces the deployable weights
inference/       what goes inside a submission container
scripts/         per-track invocations, with the submitted hyperparameters
  method_track/  pretrain.sh  finetune.sh  build.sh
  open_track/    pretrain.sh  finetune.sh  build.sh
```

## Getting started

### Installation

```bash
conda create -n fomo26 python=3.10 && conda activate fomo26
pip install -r requirements.txt
```

Preprocessing additionally needs FreeSurfer's `mri_synthstrip` on `PATH`, and
container builds need `apptainer`.

### Preprocessing

Each sequence of each session becomes its own single-channel training sample:
unzip → N4 bias-field correction → SynthStrip skull-stripping. Only
brain-extracted images are produced.

```bash
python preprocessing/preprocess_fomo300k.py \
    --src-root  /data/fomo300k \
    --out-root  /data/fomo300k_preprocessed \
    --workers 8 --shard 0/16          # shard across parallel jobs
```

Quality control is MRIQC plus an explicit outlier rule: robust z-score each IQM
within modality, and reject a scan that is an extreme outlier on at least two
independent IQMs. Run MRIQC first (`nipreps/mriqc`), then:

```bash
python preprocessing/mriqc_qc.py \
    --mriqc-out   /data/mriqc_out \
    --corpus-root /data/fomo300k_preprocessed \
    --out-tsv     mriqc_group.tsv \
    --out-pass    fomo300k_qc.txt \
    --keep-unmeasurable
```

`fomo300k_qc.txt` is what pretraining reads via `--data fomo300k_qc`.

**Open track only** — build a root where T1w and T2w share one preprocessing and
the atlas is resampled onto the native grid:

```bash
python preprocessing/build_open_track_root.py \
    --atlas-root  /data/atlas_corpus \
    --corpus-root /data/fomo300k_preprocessed \
    --out         /data/fomo300k_open --shard 0/8
```

### Pretraining

```bash
# Methods track
CORPUS=/data/fomo300k_preprocessed LIST=fomo300k_qc \
OUT=/runs/method_track NGPU=4 \
  bash scripts/method_track/pretrain.sh

# Open track
ROOT=/data/fomo300k_open LIST=fomo300k_open_qc \
OUT=/runs/open_track NGPU=4 \
  bash scripts/open_track/pretrain.sh
```

Writes `checkpoint0019.pth` (epoch 20 of 20) — the submitted checkpoint — plus a
resumable `checkpoint.pth` and `log.txt`. Both scripts are thin wrappers around
`pretraining/main.py`; run it with `--help` for the full argument list.

### Finetuning

Trains all five task heads on all of their data and writes everything a
container needs. Tasks 1/3/5 are finetuned end to end (encoder LR 1e-5, head LR
1e-3, 25 epochs, augmentation, 10-epoch warmup); tasks 2/4 finetune SwinUNETR
(150 epochs, `DiceCELoss` excluding background, pos:neg 4, no augmentation).

```bash
CKPT=/runs/method_track/checkpoint0019.pth \
DATA_ROOT=/data/fomo26_tasks \
OUT=/artifacts/method_track \
  bash scripts/method_track/finetune.sh        # open_track/ for the other track
```

Produces `encoder.pth`, `task{1,3,5}_ft.pth`, `task{2,4}_seg.pth` and
`manifest.json`. Tasks 6 and 7 are embedding tasks and ship the raw encoder, so
they need no finetuned artefact.

### Containers

Six containers per track — `task1`…`task5` and a combined `task6_and_7` — all
carrying the same `encoder.pth`.

```bash
ARTIFACTS=/artifacts/method_track \
OUTDIR=/containers/method_track \
  bash scripts/method_track/build.sh
```

The grader runs `python /app/predict.py <args>` with `/input` read-only and
`/output` writable.

## Notes

- The encoder is single-channel, so a multi-sequence case is encoded one
  sequence at a time and the embeddings averaged.
- Augmentation is intensity-only throughout pretraining: `rot` and `loc` predict
  the spatial transform, so augmenting spatially would invalidate their labels.
- Segmentation finetuning uses SwinUNETR's default `depths=(2,2,2,2)` rather
  than the pretraining depths `(2,2,18,2)`; pass `--seg-depths 2,2,18,2` to
  transfer the deeper stage-3 blocks instead.

## Acknowledgment

`pretraining/swin_unetr.py` is [MONAI](https://github.com/Project-MONAI/MONAI)'s SwinUNETR implementation, and `pretraining/utils.py` is derived from [DINO](https://github.com/facebookresearch/dino) / [DETR](https://github.com/facebookresearch/detr).

## License

Apache-2.0. Two files are derived from Apache-2.0 upstreams and keep their
notices: `pretraining/swin_unetr.py` (MONAI) and `pretraining/utils.py`
(DINO / DETR).

## Citation

The challenge paper is in preparation; a BibTeX entry will be added once it is published.
