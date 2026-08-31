#!/usr/bin/env python3
"""Assemble the Open-track training root (T1w + T2w with a shared atlas).

Open track only. The Methods track trains directly on the preprocessed corpus
and does not need this step.

Both modalities must come from the SAME preprocessing, otherwise the atlas and
morphometry heads learn "which pipeline produced this volume" instead of what
the image shows. The atlas corpus (--atlas-root) is FastSurfer-conformed (cubic,
isotropic, uint8) while the preprocessed corpus (--corpus-root) is native-space
N4 + SynthStrip float, so their shapes and affines disagree. The images for BOTH
modalities are therefore taken from the preprocessed corpus, and the FastSurfer
atlas is resampled onto the native grid instead -- conform preserves world
coordinates, so nearest-neighbour resampling carries all 101 labels across.

Layout produced (exactly what datasets.get_brain_dataset expects):
    <out>/results/*.csv                    -> symlink to the tabular targets
    <out>/participants.tsv                 -> symlink (age)
    <out>/<sess>_T1w/mri/brainmask.nii.gz  -> symlink into the new corpus
    <out>/<sess>_T1w/mri/aparc+aseg.nii.gz -> resampled atlas (real file)
    <out>/<sess>_T2w/mri/brainmask.nii.gz  -> symlink into the new corpus

T1w is restricted to sessions the atlas corpus actually covers, so the atlas /
morphometry / radiomics targets exist; T2w is every T2w the preprocessed corpus
has, and borrows its tabular targets from the session's T1w at training time
(pretraining/main.py --borrow-labels-from T1w).

Usage:
  python build_open_track_root.py --atlas-root <atlas corpus> \
      --corpus-root <preprocessed root> --out <open-track root> [--shard 0/8]
"""
import argparse
import os
import time

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


def link(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        return
    os.symlink(os.path.abspath(src), dst)   # absolute: relative links dangle


def do_t1w(name, out_root, atlas_root, corpus_root):
    """Symlink the native image, resample+write the atlas. Returns status."""
    d = os.path.join(out_root, name, "mri")
    os.makedirs(d, exist_ok=True)
    link(os.path.join(corpus_root, name, "mri", "brainmask.nii.gz"),
         os.path.join(d, "brainmask.nii.gz"))

    dst = os.path.join(d, "aparc+aseg.nii.gz")
    if os.path.isfile(dst):
        return "skip_done"
    try:
        atl = nib.load(os.path.join(atlas_root, name, "mri", "aparc+aseg.nii.gz"))
        nat = nib.load(os.path.join(corpus_root, name, "mri", "brainmask.nii.gz"))
        res = resample_from_to(atl, nat, order=0)      # nearest keeps labels
        arr = np.asanyarray(res.dataobj).astype(np.int16)
        img = nib.Nifti1Image(arr, nat.affine)
        img.header.set_data_dtype(np.int16)
        tmp = os.path.join(d, f".atlas.{os.getpid()}.nii.gz")
        nib.save(img, tmp)
        os.replace(tmp, dst)                            # atomic
        return "ok"
    except Exception as e:
        # A handful of atlases are truncated on disk; the session still trains,
        # just without the atlas head.
        print(f"  [atlas-fail] {name}: {type(e).__name__}: {e}", flush=True)
        return "atlas_fail"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas-root", required=True,
                    help="corpus carrying aparc+aseg and results/*.csv")
    ap.add_argument("--corpus-root", required=True,
                    help="preprocessed root written by preprocess_fomo300k.py")
    ap.add_argument("--out", required=True, help="Open-track training root to build")
    ap.add_argument("--shard", default="0/1",
                    help="I/N: build only every N-th session, for parallel jobs")
    ap.add_argument("--limit", type=int, default=0,
                    help="build at most N sessions per modality; for smoke tests")
    a = ap.parse_args()
    i, n = (int(x) for x in a.shard.split("/"))

    with os.scandir(a.atlas_root) as it:
        atlas_t1 = {e.name for e in it if e.is_dir() and e.name.endswith("_T1w")}
    with os.scandir(a.corpus_root) as it:
        new_dirs = {e.name for e in it if e.is_dir()}

    t1w = sorted(atlas_t1 & new_dirs)                   # sessions we can re-use
    t2w = sorted(x for x in new_dirs if x.endswith("_T2w"))
    if a.limit:
        t1w, t2w = t1w[: a.limit], t2w[: a.limit]

    os.makedirs(a.out, exist_ok=True)
    if i == 0:
        link(os.path.join(a.atlas_root, "results"), os.path.join(a.out, "results"))
        link(os.path.join(a.atlas_root, "participants.tsv"),
             os.path.join(a.out, "participants.tsv"))
        print(f"T1w (in both corpora): {len(t1w)}\n"
              f"T2w (preprocessed corpus): {len(t2w)}", flush=True)

    mine_t1, mine_t2 = t1w[i::n], t2w[i::n]
    print(f"[{time.strftime('%H:%M:%S')}] shard {i}/{n}: "
          f"{len(mine_t1)} T1w + {len(mine_t2)} T2w", flush=True)

    tally = {}
    t0 = time.time()
    for k, name in enumerate(mine_t1, 1):
        st = do_t1w(name, a.out, a.atlas_root, a.corpus_root)
        tally[st] = tally.get(st, 0) + 1
        if k % 500 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] T1w {k}/{len(mine_t1)} {tally} "
                  f"{k/max(time.time()-t0,1):.1f}/s", flush=True)

    for name in mine_t2:
        d = os.path.join(a.out, name, "mri")
        os.makedirs(d, exist_ok=True)
        link(os.path.join(a.corpus_root, name, "mri", "brainmask.nii.gz"),
             os.path.join(d, "brainmask.nii.gz"))
        tally["t2w"] = tally.get("t2w", 0) + 1

    print(f"[{time.strftime('%H:%M:%S')}] shard {i} done: {tally}", flush=True)


if __name__ == "__main__":
    main()
