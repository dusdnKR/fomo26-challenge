#!/usr/bin/env python3
"""Turn MRIQC's per-scan IQMs into the QC-passed subject list used for pretraining.

MRIQC deliberately ships no pass/fail rule -- its group report is a set of
distributions you read for outliers. So the rule here is the standard reading of
that report, made explicit and auditable:

  * work WITHIN modality (T1w and T2w IQM distributions are not comparable)
  * robust z-score each IQM: (x - median) / (1.4826 * MAD), which is not dragged
    around by the very outliers we are trying to find
  * only score the direction that means "worse" for that IQM
  * reject a scan when it is an extreme outlier (z > --z) on at least --min-bad
    independent IQMs, so a single odd metric does not throw out a usable scan

IQMs used (all standard anatomical MRIQC outputs):
  cjv    coefficient of joint variation, GM/WM   -- higher is worse
  efc    entropy focus criterion (ghosting/blur) -- higher is worse
  qi_1   proportion of artefactual voxels        -- higher is worse
  snr_total, cnr, fber                           -- lower is worse

Input is a directory of MRIQC outputs (`sub-*_T1w.json` / `sub-*_T2w.json`,
at any depth) plus the preprocessed corpus, which is what maps a BIDS label
back to a subject folder name.

Writes the full IQM table (--out-tsv) and the newline-separated list of passing
subject folders (--out-pass) that pretraining reads via `--data <name>`.

Usage:
  python mriqc_qc.py --mriqc-out <mriqc output dir> \
      --corpus-root <preprocessed root> \
      --out-tsv mriqc_group.tsv --out-pass fomo300k_qc.txt --keep-unmeasurable
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

WORSE_WHEN_HIGH = ["cjv", "efc", "qi_1"]
WORSE_WHEN_LOW = ["snr_total", "cnr", "fber"]


def load(out_root, corpus_root):
    """Read every MRIQC IQM JSON and attach the subject folder each belongs to.

    The BIDS label IS the folder name with every non-alphanumeric character
    removed, so scanning the corpus rebuilds the mapping exactly, for every scan.
    """
    manifest = {}
    with os.scandir(corpus_root) as it:
        for e in it:
            if not e.is_dir():
                continue
            mod = e.name.rsplit("_", 1)[-1]
            if mod not in ("T1w", "T2w"):
                continue
            sid = re.sub(r"[^A-Za-z0-9]", "", e.name)
            manifest.setdefault(sid, {"folder": e.name, "modality": mod})
    print(f"folder map: {len(manifest)} entries from {corpus_root}")

    rows = []
    for p in glob.glob(os.path.join(out_root, "**", "sub-*.json"), recursive=True):
        base = os.path.basename(p)
        if not (base.startswith("sub-") and ("_T1w" in base or "_T2w" in base)):
            continue
        try:
            d = json.load(open(p))
        except Exception:
            continue
        sid = base.split("_")[0][4:]
        d["_sid"] = sid
        d["_modality"] = "T1w" if "_T1w" in base else "T2w"
        d["_folder"] = manifest.get(sid, {}).get("folder", "")
        rows.append(d)
    return pd.DataFrame(rows), manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mriqc-out", required=True, help="directory of MRIQC outputs")
    ap.add_argument("--corpus-root", required=True,
                    help="preprocessed root, used to map BIDS labels to folders")
    ap.add_argument("--out-tsv", required=True, help="full IQM table with z-scores")
    ap.add_argument("--out-pass", required=True, help="list of passing subject folders")
    ap.add_argument("--z", type=float, default=3.0,
                    help="robust-z above which an IQM counts as an outlier")
    ap.add_argument("--min-bad", type=int, default=2,
                    help="reject a scan that is an outlier on at least this many IQMs")
    ap.add_argument("--keep-unmeasurable", action="store_true",
                    help="retain scans MRIQC could not evaluate at all "
                         "(read <mriqc-out>/known_bad.txt); see the note below")
    a = ap.parse_args()

    df, manifest = load(a.mriqc_out, a.corpus_root)
    print(f"IQM records loaded : {len(df)}")
    if df.empty:
        raise SystemExit("no MRIQC IQMs found -- nothing to aggregate")

    have = [c for c in WORSE_WHEN_HIGH + WORSE_WHEN_LOW if c in df.columns]
    missing = set(WORSE_WHEN_HIGH + WORSE_WHEN_LOW) - set(have)
    if missing:
        print(f"WARNING: IQMs absent from the outputs, skipped: {sorted(missing)}")

    # A scan MRIQC failed on has no JSON at all, so it never reaches the pass
    # list -- the conservative outcome. What CAN slip through is a JSON that
    # exists with some IQM unmeasured: n_bad stays 0 and the scan passes. Report
    # how often that happens so "flag but keep" stays a decision, not an
    # assumption.
    nan_any = int(df[have].isna().any(axis=1).sum())
    nan_all = int(df[have].isna().all(axis=1).sum())
    print(f"scans with >=1 unmeasured IQM : {nan_any} ({100*nan_any/len(df):.2f}%)"
          f"   all IQMs unmeasured: {nan_all}")

    df["n_bad"] = 0
    for mod, grp in df.groupby("_modality"):
        for c in have:
            x = pd.to_numeric(grp[c], errors="coerce")
            med = np.nanmedian(x)
            mad = np.nanmedian(np.abs(x - med)) * 1.4826
            if not np.isfinite(mad) or mad <= 0:
                print(f"  {mod}/{c}: degenerate spread, skipped")
                continue
            z = (x - med) / mad
            if c in WORSE_WHEN_LOW:
                z = -z                       # score only the "worse" direction
            df.loc[grp.index, f"z_{c}"] = z
            df.loc[grp.index, "n_bad"] += (z > a.z).fillna(False).astype(int)

    df["qc_pass"] = df["n_bad"] < a.min_bad
    df.to_csv(a.out_tsv, sep="\t", index=False)

    print(f"\nrule: reject when > {a.z} robust-z on >= {a.min_bad} of {len(have)} IQMs")
    print(f"{'modality':10s} {'total':>8s} {'pass':>8s} {'reject':>8s} {'pass%':>7s}")
    for mod, grp in df.groupby("_modality"):
        p_mod = int(grp["qc_pass"].sum())
        print(f"{mod:10s} {len(grp):8d} {p_mod:8d} {len(grp)-p_mod:8d} "
              f"{100*p_mod/len(grp):6.1f}%")
    p = int(df["qc_pass"].sum())
    print(f"{'TOTAL':10s} {len(df):8d} {p:8d} {len(df)-p:8d} {100*p/len(df):6.1f}%")

    folders = sorted(x for x in df.loc[df["qc_pass"], "_folder"] if x)

    # Scans MRIQC could not evaluate at all. Dropping them looks conservative
    # but is not. The failure rate tracks the source dataset rather than image
    # quality: already skull-stripped volumes have no air background for fber and
    # qi_* to be defined on, and low-field acquisitions have too few slices. That
    # is not evidence an image is bad -- it means MRIQC had nothing to measure --
    # and excluding these would preferentially drop the tumour, metastasis,
    # infant and low-field data the segmentation tasks are about.
    kb = os.path.join(a.mriqc_out, "known_bad.txt")
    if a.keep_unmeasurable and os.path.exists(kb):
        kept = [manifest.get(sid.strip(), {}).get("folder", "")
                for sid in open(kb) if sid.strip()]
        kept = [f for f in kept if f]
        folders = sorted(set(folders) | set(kept))
        print(f"\nkeeping {len(kept)} scans MRIQC could not evaluate "
              f"(QC can only reject what it measured)")
    elif os.path.exists(kb):
        n = sum(1 for l in open(kb) if l.strip())
        print(f"\nNOTE: {n} scans MRIQC could not evaluate are being DROPPED. "
              f"Pass --keep-unmeasurable to retain them.")

    with open(a.out_pass, "w") as f:
        f.write("\n".join(folders) + "\n")
    print(f"\n-> {a.out_tsv}\n-> {a.out_pass}  ({len(folders)} folders)")


if __name__ == "__main__":
    main()
