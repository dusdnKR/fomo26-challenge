#!/usr/bin/env python3
"""FOMO26 Task 2 — meningioma segmentation. Binary mask on the input's grid."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fomo_infer as fi

APP = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flair")
    ap.add_argument("--dwi")
    ap.add_argument("--t2s")
    ap.add_argument("--swi")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    manifest = fi.load_manifest(APP)
    paths = fi.pick_paths(args, "task2", manifest)
    # The mask is written on the FIRST channel's geometry. All sequences for a
    # case are co-registered, so any of them is a valid reference; using the
    # first keeps the choice deterministic across cases.
    mask = fi.predict_mask(APP, "task2", paths, paths[0], fi.device_of_choice())
    fi.save_mask(mask, paths[0], args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
