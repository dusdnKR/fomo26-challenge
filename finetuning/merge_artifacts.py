#!/usr/bin/env python3
"""Merge per-task fit-final artefact directories into one container artefact dir.

The scalar tasks (1/3/5) and the segmentation tasks (2/4) are finetuned in
separate jobs, so that a node failure during one cannot take the others down
with it. Each job writes its own directory; this stitches them back into the
single directory build_containers.sh expects.

Refuses to merge artefacts built from different pretrained checkpoints -- that
would silently violate the challenge's single-checkpoint rule.

Usage:
  python merge_artifacts.py --out <final dir> --inputs <scalar dir> <seg dir>
"""
import argparse, json, os, shutil, sys

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--inputs", nargs="+", required=True)
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
merged, ckpt = None, None
for d in a.inputs:
    mp = os.path.join(d, "manifest.json")
    if not os.path.isfile(mp):
        sys.exit(f"{d}: no manifest.json -- did that job finish?")
    m = json.load(open(mp))
    if ckpt is None:
        ckpt, merged = m["checkpoint_sha256"], m
    elif m["checkpoint_sha256"] != ckpt:
        sys.exit(f"{d}: built from a different checkpoint "
                 f"({m['checkpoint_sha256'][:12]} vs {ckpt[:12]}) -- refusing to merge")
    else:
        merged["tasks"].update(m["tasks"])
    for t, spec in m["tasks"].items():
        src = os.path.join(d, spec["file"])
        if not os.path.isfile(src):
            sys.exit(f"{d}: manifest names {spec['file']} but it is missing")
        shutil.copy2(src, os.path.join(a.out, spec["file"]))
    enc = os.path.join(d, "encoder.pth")
    if os.path.isfile(enc) and not os.path.isfile(os.path.join(a.out, "encoder.pth")):
        shutil.copy2(enc, os.path.join(a.out, "encoder.pth"))

json.dump(merged, open(os.path.join(a.out, "manifest.json"), "w"), indent=2)
print(f"merged {len(merged['tasks'])} tasks -> {a.out}")
for t, spec in sorted(merged["tasks"].items()):
    print(f"  {t:<12} {spec['file']:<22} kind={spec.get('kind','?')}")
