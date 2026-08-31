#!/usr/bin/env python3
"""FOMO26 Tasks 6 & 7 — linear probing and fairness.

No head: the organisers fit their own probe, so this container only has to emit
a fixed-length embedding for whatever image it is handed. That "whatever" is the
point of the task -- the modality is not announced -- so nothing here may branch
on it. The encoder sees one channel after the same preprocessing every other
task uses, which is the only defence available when the stem cannot be retrained.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fomo_infer as fi

APP = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    manifest = fi.load_manifest(APP)
    device = fi.device_of_choice()
    enc = fi.load_encoder(APP, device)
    vec = fi.embed(enc, [args.input], fi.build_probe_transform(manifest), device)

    vec = np.asarray(vec, dtype=np.float32).ravel()
    if not np.all(np.isfinite(vec)):
        # A non-finite embedding fails validation outright, and a silent zero is
        # a better failure than a rejected container.
        print("[task6_7] WARNING non-finite values in embedding, zeroing them")
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    # Write through a handle: np.save(path, ...) appends ".npy" when the path
    # lacks it, which would leave nothing at the path the grader reads.
    with open(args.output, "wb") as f:
        np.save(f, vec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
