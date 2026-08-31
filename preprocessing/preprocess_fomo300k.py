#!/usr/bin/env python3
"""Preprocess downloaded FOMO300K sessions into Methods-track-legal training input.

Pipeline per session, for EVERY modality present (first run of each):
  ses-XX.zip --unzip--> raw nii.gz --N4 (shrink=4)--> bias-corrected
             --mri_synthstrip--> brainmask.nii.gz

Each sequence becomes its own single-channel training sample. Output layout:
  <out_root>/<dataset>_<sub>_<ses>_<MODALITY>/mri/brainmask.nii.gz
<MODALITY> is a single underscore-free token (T1w, T2w, FLAIR, ...) because
datasets._split_modality() recovers it by splitting on the LAST '_'.

Only brain-extracted images are produced (no seg/parcellation/surface outputs),
which is what keeps this inside the FOMO26 Methods-track preprocessing rules.

Already-processed sessions (output brainmask.nii.gz exists) are skipped, so this
is safe to re-run and to run as several parallel shards.

Requires FreeSurfer's `mri_synthstrip` on PATH.

Usage:
  python preprocess_fomo300k.py --src-root <fomo300k download> \
      --out-root <preprocessed root> --workers 8 [--shard 0/16]
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import SimpleITK as sitk


RUN_RE = re.compile(r"run-(\d+)")


def read_image_robust(path, tmp_dir):
    """sitk.ReadImage, with a fallback for headers ITK rejects as non-orthonormal.

    A minority of clinical scans (observed in PT004_ACPI) carry a gantry-tilt
    affine whose rotation submatrix is orthonormal only up to ~1e-4 - well
    within noise, but ITK's NIfTI reader refuses it outright. nibabel reads
    these fine, so on that specific failure we reload with nibabel, project
    the rotation submatrix onto its nearest orthonormal matrix via SVD (voxel
    sizes untouched, rotation changes by ~1e-4), re-save, and retry.
    """
    try:
        return sitk.ReadImage(path, sitk.sitkFloat32)
    except RuntimeError as e:
        if "orthonormal" not in str(e):
            raise
        img = nib.load(path)
        affine = img.affine.copy()
        A = affine[:3, :3]
        scales = np.linalg.norm(A, axis=0)
        Rmat = A / scales
        U, _, Vt = np.linalg.svd(Rmat)
        affine[:3, :3] = (U @ Vt) * scales
        fixed_path = os.path.join(tmp_dir, "orthonormalized.nii.gz")
        nib.save(nib.Nifti1Image(img.get_fdata(), affine, img.header), fixed_path)
        return sitk.ReadImage(fixed_path, sitk.sitkFloat32)


def find_sessions(src_root):
    """Yield (zip_path, dataset_name, sub, ses) for every complete ses-*.zip.

    Most PT* datasets are <PT_dataset>/<sub>/<ses>.zip, but PT030_OpenNeuro
    nests an extra level: <PT_dataset>/<openneuro_id>/<sub>/<ses>.zip. Walk to
    arbitrary depth and fold every path component between the top-level PT*
    folder and the immediate parent (sub) folder into dataset_name, so output
    folder names stay unique
    (e.g. PT030_OpenNeuro_ds001734_sub-01_ses-01_T1w).
    """
    for top in sorted(os.listdir(src_root)):
        top_path = os.path.join(src_root, top)
        if not os.path.isdir(top_path) or not top.startswith("PT"):
            continue
        for dirpath, dirnames, filenames in os.walk(top_path):
            dirnames.sort()
            zips = sorted(f for f in filenames if f.endswith(".zip"))
            if not zips:
                continue
            sub = os.path.basename(dirpath)
            rel_parts = os.path.relpath(dirpath, top_path).split(os.sep)[:-1]
            dataset = "_".join([top] + rel_parts)
            for fname in zips:
                ses = fname[:-4]
                yield os.path.join(dirpath, fname), dataset, sub, ses


def modality_of(member):
    """Derive the modality token from a BIDS-ish filename.

    'sub-50_ses-01_run-2_dwi_bval900.nii.gz' -> 'dwi'
    'sub-01_ses-01_T1w.nii.gz'               -> 'T1w'
    'sub-24_ses-01_acq-hr_MP2RAGE.nii.gz'    -> 'MP2RAGE'

    BIDS entities are `key-value` pairs (they contain '-'), so dropping every
    hyphenated token leaves the suffix; the first remaining token is the
    sequence type. Returning a SINGLE underscore-free token is required: the
    output folder is '<...>_<MODALITY>' and datasets._split_modality() recovers
    the modality by splitting on the LAST '_'.
    """
    base = os.path.basename(member)
    if base.endswith(".nii.gz"):
        base = base[:-7]
    suffix_toks = [t for t in base.split("_") if t and "-" not in t]
    return suffix_toks[0] if suffix_toks else None


def pick_modality_members(zip_path):
    """Return [(member, modality_token)] — one representative volume per modality.

    A session may hold several volumes of the same modality (repeat runs, or
    several b-values that all reduce to 'dwi'). We keep the first run of each
    modality, mirroring the previous T1w-only behaviour, so each modality maps
    to exactly one output folder and no two tasks collide on one path.
    """
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()

    def run_key(n):
        m = RUN_RE.search(n)
        return (int(m.group(1)) if m else 0, n)

    by_modality = {}
    for n in sorted((x for x in names if x.endswith(".nii.gz")), key=run_key):
        mod = modality_of(n)
        if mod and mod not in by_modality:
            by_modality[mod] = n
    return [(member, mod) for mod, member in by_modality.items()]


def n4_correct(img, shrink=4):
    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    img_ds = sitk.Shrink(img, [shrink] * img.GetDimension())
    mask_ds = sitk.Shrink(mask, [shrink] * img.GetDimension())
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.Execute(img_ds, mask_ds)
    log_bias_full = corrector.GetLogBiasFieldAsImage(img)
    return img / sitk.Exp(log_bias_full)


def _process_volume(zip_path, member, out_file, shrink):
    """Extract one volume, N4-correct it, skull-strip it, move it into place."""
    with tempfile.TemporaryDirectory(prefix="fomo300k_") as tmp:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract(member, tmp)
        raw_path = os.path.join(tmp, member)

        img = read_image_robust(raw_path, tmp)
        corrected = n4_correct(img, shrink=shrink)
        n4_path = os.path.join(tmp, "n4.nii.gz")
        sitk.WriteImage(corrected, n4_path)

        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        tmp_out = os.path.join(tmp, "brainmask.nii.gz")
        subprocess.run(
            ["mri_synthstrip", "-i", n4_path, "-o", tmp_out],
            check=True,
            capture_output=True,
            text=True,
        )
        shutil.move(tmp_out, out_file)


def process_one(args):
    """Process EVERY modality of one session.

    Returns (counts, errors) where counts is a dict over ok/skip_done/no_image/
    error and errors is a list of (out_name, message).
    """
    zip_path, dataset, sub, ses, out_root, shrink = args
    counts = {"ok": 0, "skip_done": 0, "no_image": 0, "error": 0}
    errors = []

    try:
        members = pick_modality_members(zip_path)
    except Exception as e:
        counts["error"] += 1
        errors.append((f"{dataset}_{sub}_{ses}", f"zip listing: {type(e).__name__}: {e}"))
        return counts, errors

    if not members:
        counts["no_image"] += 1
        return counts, errors

    for member, mod in members:
        out_name = f"{dataset}_{sub}_{ses}_{mod}"
        out_file = os.path.join(out_root, out_name, "mri", "brainmask.nii.gz")
        if os.path.isfile(out_file):
            counts["skip_done"] += 1
            continue
        try:
            _process_volume(zip_path, member, out_file, shrink)
            counts["ok"] += 1
        except subprocess.CalledProcessError as e:
            counts["error"] += 1
            errors.append((out_name, f"synthstrip: {e.stderr[-300:] if e.stderr else e}"))
        except Exception as e:
            counts["error"] += 1
            errors.append((out_name, f"{type(e).__name__}: {e}"))

    return counts, errors


def run_once(args, shard_i, shard_n):
    """One scan-and-process pass. Returns (n_considered, n_newly_ok)."""
    sessions = list(find_sessions(args.src_root))
    sessions = [s for i, s in enumerate(sessions) if i % shard_n == shard_i]
    if args.limit:
        sessions = sessions[: args.limit]

    print(f"[{time.strftime('%H:%M:%S')}] shard {shard_i}/{shard_n}: {len(sessions)} sessions to consider", flush=True)

    tasks = [(z, d, s, se, args.out_root, args.shrink) for z, d, s, se in sessions]

    # counts are per VOLUME (a session contributes one entry per modality)
    counts = {"ok": 0, "skip_done": 0, "no_image": 0, "error": 0}
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, t): t for t in tasks}
        for n_done, fut in enumerate(as_completed(futs), 1):
            sess_counts, errors = fut.result()
            for k, v in sess_counts.items():
                counts[k] += v
            for name, err in errors:
                print(f"[ERROR] {name}: {err}", flush=True)
            if n_done % 200 == 0 or n_done == len(tasks):
                elapsed = time.time() - t_start
                rate = n_done / elapsed if elapsed > 0 else 0
                print(f"[{time.strftime('%H:%M:%S')}] {n_done}/{len(tasks)} sessions "
                      f"(vols: ok={counts['ok']} skip={counts['skip_done']} "
                      f"no_image={counts['no_image']} err={counts['error']}) "
                      f"{rate:.2f} sessions/s", flush=True)

    print(f"[{time.strftime('%H:%M:%S')}] pass done. counts={counts}", flush=True)
    return len(tasks), counts["ok"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True,
                    help="root of the downloaded FOMO300K tree (PT*/ folders)")
    ap.add_argument("--out-root", required=True,
                    help="where the preprocessed subject folders are written")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shrink", type=int, default=4,
                    help="N4 downsampling factor for estimating the bias field")
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N sessions (0=all); for smoke tests")
    ap.add_argument("--shard", type=str, default="0/1",
                    help="I/N: process only sessions where index%%N==I, "
                         "for splitting the corpus across parallel jobs")
    args = ap.parse_args()

    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    run_once(args, shard_i, shard_n)


if __name__ == "__main__":
    main()
